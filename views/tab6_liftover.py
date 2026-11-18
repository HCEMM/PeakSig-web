# ===================================
# --- IMPORTS & ENVIRONMENT SETUP ---
# ===================================
import time
import pandas as pd
import streamlit as st
from liftover import get_lifter
from peaksig.ui_shell import persistent_file_uploader


# =========================================================================
# --- TAB 6: LIFT OVER (Assembly Conversion) ---
# =========================================================================
def render_tab6(tab_container, show_header=True):
    with tab_container:
        if show_header:
            st.header("🧬 Genome Build Conversion")
            st.info("Convert genomic intervals (BED files) from one reference assembly to another.")
            st.divider()

        col1, col2 = st.columns(2)
        with col1:
            source_assembly = st.selectbox("Source Assembly", ["hg19", "hg38", "mm9", "mm10", "dm3", "dm6"], index=0, key="t6_src", help="Genome assembly used by the uploaded coordinates.")
        with col2:
            target_assembly = st.selectbox("Target Assembly", ["hg38", "hg19", "mm10", "mm9", "dm6", "dm3"], index=0, key="t6_tgt", help="Genome assembly to which the coordinates will be converted.")

        liftover_file = persistent_file_uploader("Upload BED file to Lift Over", type=["bed", "narrowPeak", "broadPeak", "txt"], key="t6_file")

        if st.button("🚀 Run Lift Over", key="btn_liftover", type="primary"):
            if source_assembly == target_assembly:
                st.error("🚨 Source and Target assemblies must be different!")
            elif liftover_file is None:
                st.warning("Please upload a BED file first.")
            else:
                try:
                    start_time_t6 = time.time()
                    pbar = st.progress(0, text=f"Initializing {source_assembly} to {target_assembly} liftover...")

                    # 1. Load the Lifter (Downloads UCSC chain file automatically if missing)
                    pbar.progress(20, text="Loading UCSC Chain Files...")
                    converter = get_lifter(source_assembly, target_assembly)

                    # 2. Parse the uploaded BED file
                    pbar.progress(40, text="Parsing uploaded BED file...")
                    df = pd.read_csv(liftover_file, sep=r'\s+', header=None, comment='#', engine='python')

                    if len(df.columns) < 3:
                        st.error("Invalid BED format. Must contain at least Chromosome, Start, and End columns.")
                        st.stop()

                    # 3. Optimized Liftover Execution
                    pbar.progress(60, text="Lifting over coordinates...")

                    lifted_rows = []
                    unmapped_count = 0

                    # Standardize chromosome names
                    chroms = df[0].astype(str).apply(lambda x: x if x.startswith('chr') else f"chr{x}")
                    starts = pd.to_numeric(df[1], errors='coerce').fillna(0).astype(int)
                    ends = pd.to_numeric(df[2], errors='coerce').fillna(0).astype(int)

                    # Extra metadata columns (BED4+, narrowPeak/broadPeak attributes)
                    has_extra = len(df.columns) > 3
                    extra_data = df.iloc[:, 3:].values if has_extra else None

                    for i, (c, s, e) in enumerate(zip(chroms, starts, ends)):
                        new_start = converter.convert_coordinate(c, s)
                        new_end = converter.convert_coordinate(c, e)

                        # Both coordinates must map to the same chromosome in the target genome
                        if new_start and new_end and len(new_start) > 0 and len(new_end) > 0:
                            if new_start[0][0] == new_end[0][0]:
                                row_data = [new_start[0][0], int(new_start[0][1]), int(new_end[0][1])]
                                if has_extra:
                                    row_data.extend(list(extra_data[i]))
                                lifted_rows.append(row_data)
                            else:
                                unmapped_count += 1
                        else:
                            unmapped_count += 1

                    pbar.progress(90, text="Generating new BED file...")

                    if len(lifted_rows) == 0:
                        st.error("🚨 0 regions successfully mapped! Please check if your Source Assembly is correct.")
                    else:
                        out_df = pd.DataFrame(lifted_rows)
                        out_bed_str = out_df.to_csv(sep='\t', header=False, index=False)

                        st.session_state['t6_lifted_bed'] = out_bed_str
                        st.session_state['t6_total_in'] = len(df)
                        st.session_state['t6_mapped'] = len(lifted_rows)
                        st.session_state['t6_unmapped'] = unmapped_count
                        st.session_state['t6_run_time'] = time.time() - start_time_t6
                        st.session_state['tab6_executed'] = True

                        pbar.progress(100, text="Complete!")
                        time.sleep(0.3)
                        pbar.empty()

                except Exception as e:
                    import traceback
                    st.error("🚨 Liftover Error")
                    st.code(traceback.format_exc())

        # --- Render Results & Download Block ---
        if st.session_state.get('tab6_executed') and 't6_lifted_bed' in st.session_state:
            st.divider()
            n_mapped = st.session_state['t6_mapped']
            n_unmapped = st.session_state['t6_unmapped']
            n_total = st.session_state['t6_total_in']
            pct_mapped = (n_mapped / n_total) * 100 if n_total > 0 else 0.0

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Successfully Mapped", f"{n_mapped:,}", f"{pct_mapped:.1f}% Recovery")
            col_m2.metric("Unmapped / Split Regions", f"{n_unmapped:,}", delta=f"-{(100 - pct_mapped):.1f}%", delta_color="inverse")
            col_m3.metric("Execution Time", f"{st.session_state['t6_run_time']:.2f} s")

            st.success(f"✅ Conversion complete: **{source_assembly}** ➔ **{target_assembly}**")

            st.download_button(
                label="📥 Download Lifted BED File",
                data=st.session_state['t6_lifted_bed'],
                file_name=f"lifted_{source_assembly}_to_{target_assembly}.bed",
                mime="text/plain",
                type="primary"
            )
