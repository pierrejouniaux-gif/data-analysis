import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Function to load and prepare data
@st.cache_data
def load_data():
    try:
        # Load file with correct separator and decimal format
        kpi_df = pd.read_csv('qar_leg_kpis.csv', delimiter=';', decimal=',')
        # Display available columns
        st.write("Available columns in the file:", kpi_df.columns.tolist())
        # Convert necessary columns to numeric types
        numeric_cols = [
            'climb_time_s', 'climb_dist_nm', 'climb_fuel_kg', 'climb_ias_avg',
            'climb_tas_avg', 'climb_gs_avg', 'climb_tq_avg', 'climb_oat_c_avg',
            'cruise_time_s', 'cruise_dist_nm', 'cruise_fuel_kg', 'cruise_ias_avg',
            'cruise_tas_avg', 'cruise_gs_avg', 'cruise_tq_avg', 'cruise_oat_c_avg',
            'alt_cruise_ft', 'descent_time_s', 'descent_dist_nm', 'descent_fuel_kg',
            'descent_ias_avg', 'descent_tas_avg', 'descent_gs_avg', 'descent_tq_avg',
            'descent_oat_c_avg', 'total_time_s', 'total_dist_nm', 'total_fuel_kg',
            'total_ias_avg', 'total_tas_avg', 'total_gs_avg', 'total_tq_avg',
            'total_oat_c_avg'
        ]
        for col in numeric_cols:
            if col in kpi_df.columns:
                kpi_df[col] = pd.to_numeric(kpi_df[col], errors='coerce')

        # Calculate distance consumption using TAS
        kpi_df['fuel_per_nm'] = kpi_df.apply(
            lambda row: row['cruise_fuel_kg'] / (row['cruise_tas_avg'] * (row['cruise_time_s'] / 3600))
            if row['cruise_tas_avg'] != 0 and not pd.isna(row['cruise_tas_avg']) and not pd.isna(row['cruise_time_s'])
            else None, axis=1)

        # Calculate delta ISA
        kpi_df['delta_isa'] = kpi_df.apply(
            lambda row: row['cruise_oat_c_avg'] - (2 * row['alt_cruise_ft'] / 1000)
            if not pd.isna(row['cruise_oat_c_avg']) and not pd.isna(row['alt_cruise_ft'])
            else None, axis=1)

        return kpi_df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

kpi_df = load_data()

if not kpi_df.empty:
    # Helicopter type selection
    if 'Type' not in kpi_df.columns:
        st.warning("The 'Type' column is missing. Using registration extracted from filename.")
        kpi_df['Type'] = kpi_df['filename'].str[:3]  # Example: extract first 3 characters

    helicopter_types = kpi_df['Type'].unique()
    if len(helicopter_types) > 0:
        selected_type = st.sidebar.selectbox('Helicopter Type', helicopter_types)

        # Filter data by type
        filtered_df = kpi_df[kpi_df['Type'] == selected_type]

        # Remove rows where distance consumption is None
        filtered_df = filtered_df.dropna(subset=['fuel_per_nm'])

        if not filtered_df.empty:
            st.write(f"Filtered data for {selected_type}: {len(filtered_df)} rows")

            # Create buckets for IAS, TQ and delta ISA
            ias_bin_size = st.sidebar.slider('IAS bucket size (knots)', 5, 20, 10)
            tq_bin_size = st.sidebar.slider('TQ bucket size (%)', 2, 10, 5)
            delta_isa_bin_size = st.sidebar.slider('Delta ISA bucket size (°C)', 2, 10, 5)

            # Use specific columns
            ias_col = 'cruise_ias_avg'
            tq_col = 'cruise_tq_avg'

            if ias_col in filtered_df.columns and tq_col in filtered_df.columns and 'delta_isa' in filtered_df.columns:
                ias_min, ias_max = float(filtered_df[ias_col].min()), float(filtered_df[ias_col].max())
                tq_min, tq_max = float(filtered_df[tq_col].min()), float(filtered_df[tq_col].max())
                delta_isa_min, delta_isa_max = float(filtered_df['delta_isa'].min()), float(filtered_df['delta_isa'].max())

                bins_ias = np.arange(ias_min // ias_bin_size * ias_bin_size,
                                   ias_max // ias_bin_size * ias_bin_size + ias_bin_size,
                                   ias_bin_size)
                bins_tq = np.arange(tq_min // tq_bin_size * tq_bin_size,
                                   tq_max // tq_bin_size * tq_bin_size + tq_bin_size,
                                   tq_bin_size)
                bins_delta_isa = np.arange(delta_isa_min // delta_isa_bin_size * delta_isa_bin_size,
                                         delta_isa_max // delta_isa_bin_size * delta_isa_bin_size + delta_isa_bin_size,
                                         delta_isa_bin_size)

                filtered_df['ias_bucket'] = pd.cut(filtered_df[ias_col], bins=bins_ias, right=False)
                filtered_df['tq_bucket'] = pd.cut(filtered_df[tq_col], bins=bins_tq, right=False)
                filtered_df['delta_isa_bucket'] = pd.cut(filtered_df['delta_isa'], bins=bins_delta_isa, right=False)

                # Check buckets
                st.write("IAS Buckets:", filtered_df['ias_bucket'].unique())
                st.write("TQ Buckets:", filtered_df['tq_bucket'].unique())
                st.write("Delta ISA Buckets:", filtered_df['delta_isa_bucket'].unique())

                # Group by altitude, ias_bucket, tq_bucket and delta_isa_bucket
                if 'alt_cruise_ft' in filtered_df.columns and 'fuel_per_nm' in filtered_df.columns:
                    result = filtered_df.groupby(['alt_cruise_ft', 'ias_bucket', 'tq_bucket', 'delta_isa_bucket']).agg({
                        'fuel_per_nm': ['mean', 'count']
                    }).reset_index()
                    result.columns = ['alt_cruise_ft', 'ias_bucket', 'tq_bucket', 'delta_isa_bucket', 'fuel_per_nm_mean', 'count']

                    # Select IAS, TQ and delta ISA buckets to compare
                    ias_buckets = sorted(result['ias_bucket'].unique())
                    tq_buckets = sorted(result['tq_bucket'].unique())
                    delta_isa_buckets = sorted(result['delta_isa_bucket'].unique())

                    if len(ias_buckets) > 0 and len(tq_buckets) > 0 and len(delta_isa_buckets) > 0:
                        selected_ias_buckets = st.sidebar.multiselect('Select IAS Buckets', ias_buckets, default=[ias_buckets[0]])
                        selected_tq_buckets = st.sidebar.multiselect('Select TQ Buckets', tq_buckets, default=[tq_buckets[0]])
                        selected_delta_isa_buckets = st.sidebar.multiselect('Select Delta ISA Buckets', delta_isa_buckets, default=[delta_isa_buckets[0]])

                        # Filter results based on selected buckets
                        filtered_result = result[
                            result['ias_bucket'].isin(selected_ias_buckets) &
                            result['tq_bucket'].isin(selected_tq_buckets) &
                            result['delta_isa_bucket'].isin(selected_delta_isa_buckets)
                        ]

                        if not filtered_result.empty:
                            # Create color mapping for delta ISA buckets and markers for IAS/TQ buckets
                            colors = sns.color_palette('husl', n_colors=len(selected_delta_isa_buckets))
                            markers = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h', 'H', 'X']

                            # Display the plot
                            st.title(f'Fuel Consumption Comparison (Fuel/NM) for {selected_type}')
                            fig, ax = plt.subplots(figsize=(14, 8))

                            # Plot points for each delta ISA, IAS and TQ bucket
                            for idx, delta_isa_bucket in enumerate(selected_delta_isa_buckets):
                                for jdx, ias_bucket in enumerate(selected_ias_buckets):
                                    for kdx, tq_bucket in enumerate(selected_tq_buckets):
                                        bucket_data = filtered_result[
                                            (filtered_result['ias_bucket'] == ias_bucket) &
                                            (filtered_result['tq_bucket'] == tq_bucket) &
                                            (filtered_result['delta_isa_bucket'] == delta_isa_bucket)
                                        ]
                                        if not bucket_data.empty:
                                            ax.scatter(bucket_data['alt_cruise_ft'], bucket_data['fuel_per_nm_mean'],
                                                       color=colors[idx],
                                                       marker=markers[jdx % len(markers)],
                                                       s=100, label=f'ISA: {delta_isa_bucket}, IAS: {ias_bucket}, TQ: {tq_bucket}')
                                            # Add annotations for data count
                                            for _, row in bucket_data.iterrows():
                                                ax.annotate(f'n={row["count"]}', (row['alt_cruise_ft'], row['fuel_per_nm_mean']),
                                                            textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)

                            ax.set_title('Average Fuel Consumption (Fuel/NM) by Altitude, IAS/TQ and Delta ISA Buckets')
                            ax.set_xlabel('Altitude (ft)')
                            ax.set_ylabel('Fuel/NM (kg/NM)')
                            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                            ax.grid(True)
                            st.pyplot(fig)
                        else:
                            st.warning("No data available for selected buckets.")
                    else:
                        st.warning("No buckets available for selection.")
                else:
                    st.warning("Required columns missing for grouping.")
            else:
                st.warning("Required columns missing to create buckets.")
        else:
            st.warning(f"No data available for selected helicopter type: {selected_type}")
    else:
        st.warning("No helicopter types found in data.")
else:
    st.warning("No data loaded.")
