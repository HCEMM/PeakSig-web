"""Fit prototypes on frequent binary patterns, then label every eligible peak."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from peaksig.exceptions import InputValidationError


@dataclass(frozen=True)
class PatternClusters:
    peak_positions: np.ndarray
    peak_patterns: np.ndarray
    packed: np.ndarray
    occurrences: np.ndarray
    fit_ids: np.ndarray
    cluster: np.ndarray
    status: np.ndarray
    similarity: np.ndarray
    runner_up: np.ndarray
    n_samples: int

    def binary(self, ids):
        return np.unpackbits(self.packed[ids], axis=1, count=self.n_samples)

    def peak_table(self, index):
        ids = self.peak_patterns
        return pd.DataFrame({
            "peak_id": index.take(self.peak_positions),
            "cluster": self.cluster[ids],
            "pattern_id": ids + 1,
            "pattern_occurrences": self.occurrences[ids],
            "assignment": self.status[ids],
            "best_jaccard": self.similarity[ids],
            "runner_up_jaccard": self.runner_up[ids],
        })

    def pattern_table(self):
        return pd.DataFrame({
            "pattern_id": np.arange(len(self.occurrences)) + 1,
            "peak_count": self.occurrences,
            "cluster": self.cluster,
            "assignment": self.status,
            "best_jaccard": self.similarity,
            "runner_up_jaccard": self.runner_up,
            "jaccard_margin": self.similarity - self.runner_up,
        })

    def prototype_profiles(self) -> pd.DataFrame:
        """Fraction of member peaks present in each sample, including inferred members."""
        retained = np.flatnonzero(self.cluster > 0)
        ordered = retained[np.argsort(self.cluster[retained], kind="stable")]
        groups, starts, sizes = np.unique(self.cluster[ordered], return_index=True, return_counts=True)
        profiles = []
        block_rows = max(1, 2_000_000 // self.n_samples)
        for offset, size in zip(starts, sizes):
            ids = ordered[offset:offset + size]
            present = np.zeros(self.n_samples, dtype=float)
            for start in range(0, len(ids), block_rows):
                block = ids[start:start + block_rows]
                present += self.occurrences[block] @ self.binary(block)
            profiles.append(present / self.occurrences[ids].sum())
        return pd.DataFrame(profiles, index=groups, columns=range(self.n_samples))


def _fit_labels(fitted, weights, *, method, k, seed, linkage_method, criterion, cut, deep_split, min_size):
    if len(fitted) == 1:
        return np.ones(1, dtype=int)
    if method == "kmeans":
        model = KMeans(n_clusters=min(k, len(fitted)), random_state=seed, n_init=25)
        return model.fit_predict(fitted.astype(float), sample_weight=weights) + 1
    if method != "dtc":
        raise ValueError(f"Unknown pattern clustering method: {method}")

    scores = PCA(n_components=min(20, fitted.shape[1], len(fitted) - 1), random_state=seed).fit_transform(fitted)
    tree = linkage(scores, method=linkage_method)
    threshold = cut * tree[:, 2].max() if criterion == "distance" else cut
    labels = fcluster(tree, t=threshold, criterion=criterion)
    if deep_split:
        next_group = labels.max() + 1
        counts = np.bincount(labels, weights=weights)
        large_branch = weights.sum() * max(0.12, 0.35 - deep_split * 0.05)
        for label in np.flatnonzero(counts > large_branch):
            members = np.flatnonzero(labels == label)
            k_branch = min(len(members), 4, max(2, deep_split))
            if k_branch < 2 or weights[members].sum() < 2 * min_size:
                continue
            branch = KMeans(n_clusters=k_branch, random_state=seed, n_init=10).fit_predict(
                scores[members], sample_weight=weights[members]
            )
            big_enough = np.flatnonzero(np.bincount(branch, weights=weights[members]) >= min_size)
            if len(big_enough) >= 2:
                for code in big_enough[1:]:
                    labels[members[branch == code]] = next_group
                    next_group += 1
    return labels


def _assign_matches(packed, n_samples, query_ids, fitted, reference_groups, *, minimum, margin):
    """Best Jaccard match per distinct prototype, via bounded sparse products."""
    groups, group_codes = np.unique(reference_groups, return_inverse=True)
    references = sparse.csr_matrix(fitted, dtype=np.int32)
    active_ref = np.asarray(references.sum(axis=1)).ravel()
    transposed = references.T.tocsr()
    labels = np.zeros(len(query_ids), dtype=int)
    best = np.full(len(query_ids), np.nan)
    second = np.full(len(query_ids), np.nan)
    status = np.full(len(query_ids), "weak match", dtype="<U20")
    # Bound even the dense worst-case intersection output independently of peak count.
    block_size = max(1, min(256, 1_000_000 // max(n_samples, len(fitted))))
    for start in range(0, len(query_ids), block_size):
        chunk = query_ids[start:start + block_size]
        query = sparse.csr_matrix(np.unpackbits(packed[chunk], axis=1, count=n_samples), dtype=np.int32)
        active_query = np.asarray(query.sum(axis=1)).ravel()
        common = (query @ transposed).tocoo()
        by_group = np.zeros((len(chunk), len(groups)), dtype=float)
        union = active_query[common.row] + active_ref[common.col] - common.data
        np.maximum.at(by_group, (common.row, group_codes[common.col]), common.data / union)
        winner = by_group.argmax(axis=1)
        first_score = by_group[np.arange(len(chunk)), winner]
        accepted = first_score >= minimum
        ambiguous = np.zeros(len(chunk), dtype=bool)
        if len(groups) > 1:
            by_group[np.arange(len(chunk)), winner] = -1
            second_score = by_group.max(axis=1)
            second[start:start + len(chunk)] = second_score
            ambiguous = accepted & ((first_score - second_score) <= margin + 1e-12)
        accepted &= ~ambiguous
        dest = slice(start, start + len(chunk))
        best[dest] = first_score
        labels[dest] = np.where(accepted, groups[winner], 0)
        status[dest] = np.select([accepted, ambiguous], ["matched", "ambiguous"], default="weak match")
    return labels, status, best, second


PATTERN_DEFAULT_MAX_PATTERNS = 20_000
PATTERN_DEFAULT_CUT_HEIGHT = 0.85
PATTERN_DEFAULT_DEEP_SPLIT = 0


def cluster_patterns(
    matrix, *, min_active, max_active, max_patterns=PATTERN_DEFAULT_MAX_PATTERNS, method="kmeans", k=3,
    seed=42, linkage_method="ward", criterion="distance", cut=PATTERN_DEFAULT_CUT_HEIGHT,
    deep_split=PATTERN_DEFAULT_DEEP_SPLIT,
    min_size=1, reassign_pruned=False, minimum=0.50, margin=0.05,
) -> PatternClusters:
    """Filter eligible loci, collapse exact patterns, and expand assignments back to loci."""
    values = np.asarray(matrix, dtype=np.uint8)
    counts = values.sum(axis=1)
    positions = np.flatnonzero((counts >= min_active) & (counts <= max_active))
    packed = np.packbits(values, axis=1)[positions]
    if not len(positions) or not values.shape[1]:
        raise InputValidationError("No peaks matched the active-sample filters.")
    if max_patterns < 1:
        raise InputValidationError("The maximum pattern count must be at least one.")
    records = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, inverse, occurrences = np.unique(records, return_index=True, return_inverse=True, return_counts=True)
    packed = packed[first]
    # np.unique orders the bit keys; stable sorting gives an input-order-independent tie break.
    fit_ids = np.argsort(-occurrences, kind="stable")[:max_patterns]
    fitted = np.unpackbits(packed[fit_ids], axis=1, count=values.shape[1])
    raw_labels = _fit_labels(
        fitted, occurrences[fit_ids], method=method, k=k, seed=seed, linkage_method=linkage_method,
        criterion=criterion, cut=cut, deep_split=deep_split, min_size=min_size,
    )
    weight_by_group = np.bincount(raw_labels, weights=occurrences[fit_ids])
    ordered_groups = sorted(np.unique(raw_labels), key=lambda label: (-weight_by_group[label], label))
    kept = [label for label in ordered_groups if weight_by_group[label] >= min_size] or ordered_groups[:1]
    remap = {label: i + 1 for i, label in enumerate(kept)}
    fit_labels = np.array([remap.get(label, 0) for label in raw_labels])
    n_patterns = len(packed)
    label = np.zeros(n_patterns, dtype=int)
    status = np.full(n_patterns, "pending", dtype="<U20")
    similarity = np.full(n_patterns, np.nan)
    runner_up = np.full(n_patterns, np.nan)
    label[fit_ids] = fit_labels
    retained = fit_labels > 0
    status[fit_ids] = np.where(retained, "fitted", "pruned")
    candidate_ids = np.flatnonzero((status == "pending") | ((status == "pruned") & reassign_pruned))
    if len(candidate_ids):
        label[candidate_ids], status[candidate_ids], similarity[candidate_ids], runner_up[candidate_ids] = _assign_matches(
            packed, values.shape[1], candidate_ids, fitted[retained], fit_labels[retained],
            minimum=minimum, margin=margin,
        )
    return PatternClusters(
        positions, inverse, packed, occurrences, fit_ids, label, status, similarity, runner_up, values.shape[1]
    )
