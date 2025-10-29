import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load data
@st.cache_data
def load_data():
    kpi_df = pd.read_csv('qar_leg_kpis.csv', delimiter=';', decimal=',')
    kpi_df['cruise_fuel_kg'] = pd.to_numeric(kpi_df['cruise_fuel_kg'], errors='coerce')
    kpi_df['cruise_tas_avg'] = pd.to_numeric(kpi_df['cruise_tas_avg'], errors='coerce')
    kpi_df['cruise_time_s'] = pd.to_numeric(kpi_df['cruise_time_s'], errors='coerce')
    kpi_df['cruise_oat_c_avg'] = pd.to_numeric(kpi_df['cruise_oat_c_avg'], errors='coerce')
    kpi_df['alt_cruise_ft'] = pd.to_numeric(kpi_df['alt_cruise_ft'], errors='coerce')
    kpi_df['cruise_ias_avg'] = pd.to_numeric(kpi_df['cruise_ias_avg'], errors='coerce')
    kpi_df['cruise_tq_avg'] = pd.to_numeric(kpi_df['cruise_tq_avg'], errors='coerce')
    kpi_df['cruise_gs_avg'] = pd.to_numeric(kpi_df['cruise_gs_avg'], errors='coerce')
    kpi_df['cruise_dist_nm'] = pd.to_numeric(kpi_df['cruise_dist_nm'], errors='coerce')

    # Calculate specific consumption (Fuel/NM) using TAS
    kpi_df['fuel_per_nm'] = kpi_df.apply(
        lambda row: row['cruise_fuel_kg'] / (row['cruise_tas_avg'] * (row['cruise_time_s'] / 3600))
        if row['cruise_tas_avg'] != 0 and not pd.isna(row['cruise_tas_avg']) and not pd.isna(row['cruise_time_s'])
        else None, axis=1)

    # Calculate delta ISA
    kpi_df['delta_isa'] = kpi_df['cruise_oat_c_avg'] - (2 * kpi_df['alt_cruise_ft'] / 1000)

    # Calculate effective wind (TAS - GS)
    kpi_df['wind_effect'] = kpi_df['cruise_tas_avg'] - kpi_df['cruise_gs_avg']

    return kpi_df

kpi_df = load_data()

# Display available columns for verification
st.write("Available columns in the file:", kpi_df.columns.tolist())

# Select helicopter type
helicopter_types = kpi_df['Type'].unique()

# Add checkbox to remove outliers
remove_outliers = st.checkbox("Remove outliers")

# Global statistics for all types combined
st.title("Global Statistics (All Types Combined)")

# Function to calculate totals
def calculate_totals(df):
    totals = {
        'Number of flights': len(df),
        'Total flight time (hours)': df['cruise_time_s'].sum() / 3600,
        'Total distance (NM)': df['cruise_dist_nm'].sum(),
        'Total fuel consumption (kg)': df['cruise_fuel_kg'].sum(),
        'Average fuel consumption per flight (kg)': df['cruise_fuel_kg'].mean(),
        'Average specific consumption (kg/NM)': df['fuel_per_nm'].mean(),
        'Average altitude (ft)': df['alt_cruise_ft'].mean(),
        'Average ground speed (GS) (knots)': df['cruise_gs_avg'].mean(),
        'Average true airspeed (TAS) (knots)': df['cruise_tas_avg'].mean(),
        'Average torque (TQ) (%)': df['cruise_tq_avg'].mean()
    }
    return totals

# Calculate and display global statistics
global_totals = calculate_totals(kpi_df)
st.write("### Global Statistics")
for key, value in global_totals.items():
    st.write(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")

# Descriptive statistics by helicopter type
st.title("Descriptive Statistics by Helicopter Type")

# Global statistics with visualizations
st.write("### Global Distributions (All Types Combined)")
global_data = kpi_df.copy()
if remove_outliers:
    def remove_outliers(df, column):
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

    numeric_columns = ['alt_cruise_ft', 'cruise_ias_avg', 'cruise_tq_avg', 'cruise_oat_c_avg',
                      'delta_isa', 'cruise_gs_avg', 'wind_effect', 'cruise_fuel_kg',
                      'fuel_per_nm', 'cruise_time_s', 'cruise_dist_nm']
    for column in numeric_columns:
        if column in global_data.columns:
            global_data = remove_outliers(global_data, column)

# Visualization of global distributions
fig, ax = plt.subplots(5, 2, figsize=(16, 30))
# Altitude
sns.histplot(global_data['alt_cruise_ft'], kde=True, ax=ax[0, 0], color='blue')
ax[0, 0].set_title('Global Altitude Distribution')
# IAS
sns.histplot(global_data['cruise_ias_avg'], kde=True, ax=ax[0, 1], color='green')
ax[0, 1].set_title('Global IAS Distribution')
# TQ
sns.histplot(global_data['cruise_tq_avg'], kde=True, ax=ax[1, 0], color='red')
ax[1, 0].set_title('Global TQ Distribution')
# OAT
sns.histplot(global_data['cruise_oat_c_avg'], kde=True, ax=ax[1, 1], color='purple')
ax[1, 1].set_title('Global OAT Distribution')
# Ground Speed (GS)
sns.histplot(global_data['cruise_gs_avg'], kde=True, ax=ax[2, 0], color='orange')
ax[2, 0].set_title('Global Ground Speed (GS) Distribution')
# Wind Effect (TAS - GS)
sns.histplot(global_data['wind_effect'], kde=True, ax=ax[2, 1], color='brown')
ax[2, 1].set_title('Global Wind Effect (TAS - GS) Distribution')
# Cruise Fuel Consumption (kg)
sns.histplot(global_data['cruise_fuel_kg'], kde=True, ax=ax[3, 0], color='pink')
ax[3, 0].set_title('Global Cruise Fuel Consumption (kg) Distribution')
# Specific Consumption (Fuel/NM)
sns.histplot(global_data['fuel_per_nm'].dropna(), kde=True, ax=ax[3, 1], color='gray')
ax[3, 1].set_title('Global Specific Consumption (Fuel/NM) Distribution')
# Flight Time (s)
sns.histplot(global_data['cruise_time_s'], kde=True, ax=ax[4, 0], color='cyan')
ax[4, 0].set_title('Global Flight Time (s) Distribution')
# Cruise Distance (NM)
sns.histplot(global_data['cruise_dist_nm'], kde=True, ax=ax[4, 1], color='lime')
ax[4, 1].set_title('Global Cruise Distance (NM) Distribution')
st.pyplot(fig)

# Global boxplots
st.write("### Global Boxplots (All Types Combined)")
fig, ax = plt.subplots(5, 2, figsize=(16, 30))
# Altitude
sns.boxplot(x=global_data['alt_cruise_ft'], ax=ax[0, 0], color='blue')
ax[0, 0].set_title('Global Altitude Boxplot')
# IAS
sns.boxplot(x=global_data['cruise_ias_avg'], ax=ax[0, 1], color='green')
ax[0, 1].set_title('Global IAS Boxplot')
# TQ
sns.boxplot(x=global_data['cruise_tq_avg'], ax=ax[1, 0], color='red')
ax[1, 0].set_title('Global TQ Boxplot')
# OAT
sns.boxplot(x=global_data['cruise_oat_c_avg'], ax=ax[1, 1], color='purple')
ax[1, 1].set_title('Global OAT Boxplot')
# Ground Speed (GS)
sns.boxplot(x=global_data['cruise_gs_avg'], ax=ax[2, 0], color='orange')
ax[2, 0].set_title('Global Ground Speed (GS) Boxplot')
# Wind Effect (TAS - GS)
sns.boxplot(x=global_data['wind_effect'], ax=ax[2, 1], color='brown')
ax[2, 1].set_title('Global Wind Effect (TAS - GS) Boxplot')
# Cruise Fuel Consumption (kg)
sns.boxplot(x=global_data['cruise_fuel_kg'], ax=ax[3, 0], color='pink')
ax[3, 0].set_title('Global Cruise Fuel Consumption (kg) Boxplot')
# Specific Consumption (Fuel/NM)
sns.boxplot(x=global_data['fuel_per_nm'].dropna(), ax=ax[3, 1], color='gray')
ax[3, 1].set_title('Global Specific Consumption (Fuel/NM) Boxplot')
# Flight Time (s)
sns.boxplot(x=global_data['cruise_time_s'], ax=ax[4, 0], color='cyan')
ax[4, 0].set_title('Global Flight Time (s) Boxplot')
# Cruise Distance (NM)
sns.boxplot(x=global_data['cruise_dist_nm'], ax=ax[4, 1], color='lime')
ax[4, 1].set_title('Global Cruise Distance (NM) Boxplot')
st.pyplot(fig)

# Statistics by helicopter type
for helicopter_type in helicopter_types:
    st.subheader(f"Helicopter Type: {helicopter_type}")
    helicopter_data = kpi_df[kpi_df['Type'] == helicopter_type]

    if remove_outliers:
        # Apply outlier removal for each numeric column
        for column in numeric_columns:
            if column in helicopter_data.columns:
                helicopter_data = remove_outliers(helicopter_data, column)

    # Statistics for each parameter
    st.write("### Cruise Altitude (ft)")
    altitude_stats = helicopter_data['alt_cruise_ft'].describe()
    st.write(altitude_stats)

    st.write("### IAS (knots)")
    ias_stats = helicopter_data['cruise_ias_avg'].describe()
    st.write(ias_stats)

    st.write("### TQ (%)")
    tq_stats = helicopter_data['cruise_tq_avg'].describe()
    st.write(tq_stats)

    st.write("### OAT (°C)")
    oat_stats = helicopter_data['cruise_oat_c_avg'].describe()
    st.write(oat_stats)

    st.write("### Delta ISA (°C)")
    delta_isa_stats = helicopter_data['delta_isa'].describe()
    st.write(delta_isa_stats)

    st.write("### Ground Speed (GS) (knots)")
    gs_stats = helicopter_data['cruise_gs_avg'].describe()
    st.write(gs_stats)

    st.write("### Wind Effect (TAS - GS) (knots)")
    wind_effect_stats = helicopter_data['wind_effect'].describe()
    st.write(wind_effect_stats)

    st.write("### Cruise Fuel Consumption (kg)")
    fuel_stats = helicopter_data['cruise_fuel_kg'].describe()
    st.write(fuel_stats)

    st.write("### Specific Consumption (Fuel/NM) (kg/NM)")
    fuel_per_nm_stats = helicopter_data['fuel_per_nm'].describe()
    st.write(fuel_per_nm_stats)

    st.write("### Flight Time (s)")
    time_stats = helicopter_data['cruise_time_s'].describe()
    st.write(time_stats)

    st.write("### Cruise Distance (NM)")
    distance_stats = helicopter_data['cruise_dist_nm'].describe()
    st.write(distance_stats)

    # Calculate totals for this type
    type_totals = calculate_totals(helicopter_data)
    st.write("### Totals for this type")
    for key, value in type_totals.items():
        st.write(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")

    # Visualization of distributions
    st.write("### Distributions")
    fig, ax = plt.subplots(5, 2, figsize=(16, 30))
    # Altitude
    sns.histplot(helicopter_data['alt_cruise_ft'], kde=True, ax=ax[0, 0])
    ax[0, 0].set_title('Altitude Distribution')
    # IAS
    sns.histplot(helicopter_data['cruise_ias_avg'], kde=True, ax=ax[0, 1])
    ax[0, 1].set_title('IAS Distribution')
    # TQ
    sns.histplot(helicopter_data['cruise_tq_avg'], kde=True, ax=ax[1, 0])
    ax[1, 0].set_title('TQ Distribution')
    # OAT
    sns.histplot(helicopter_data['cruise_oat_c_avg'], kde=True, ax=ax[1, 1])
    ax[1, 1].set_title('OAT Distribution')
    # Ground Speed (GS)
    sns.histplot(helicopter_data['cruise_gs_avg'], kde=True, ax=ax[2, 0])
    ax[2, 0].set_title('Ground Speed (GS) Distribution')
    # Wind Effect (TAS - GS)
    sns.histplot(helicopter_data['wind_effect'], kde=True, ax=ax[2, 1])
    ax[2, 1].set_title('Wind Effect (TAS - GS) Distribution')
    # Cruise Fuel Consumption (kg)
    sns.histplot(helicopter_data['cruise_fuel_kg'], kde=True, ax=ax[3, 0])
    ax[3, 0].set_title('Cruise Fuel Consumption (kg) Distribution')
    # Specific Consumption (Fuel/NM)
    sns.histplot(helicopter_data['fuel_per_nm'].dropna(), kde=True, ax=ax[3, 1])
    ax[3, 1].set_title('Specific Consumption (Fuel/NM) Distribution')
    # Flight Time (s)
    sns.histplot(helicopter_data['cruise_time_s'], kde=True, ax=ax[4, 0])
    ax[4, 0].set_title('Flight Time (s) Distribution')
    # Cruise Distance (NM)
    sns.histplot(helicopter_data['cruise_dist_nm'], kde=True, ax=ax[4, 1])
    ax[4, 1].set_title('Cruise Distance (NM) Distribution')
    st.pyplot(fig)

    # Boxplots
    st.write("### Boxplots")
    fig, ax = plt.subplots(5, 2, figsize=(16, 30))
    # Altitude
    sns.boxplot(x=helicopter_data['alt_cruise_ft'], ax=ax[0, 0])
    ax[0, 0].set_title('Altitude Boxplot')
    # IAS
    sns.boxplot(x=helicopter_data['cruise_ias_avg'], ax=ax[0, 1])
    ax[0, 1].set_title('IAS Boxplot')
    # TQ
    sns.boxplot(x=helicopter_data['cruise_tq_avg'], ax=ax[1, 0])
    ax[1, 0].set_title('TQ Boxplot')
    # OAT
    sns.boxplot(x=helicopter_data['cruise_oat_c_avg'], ax=ax[1, 1])
    ax[1, 1].set_title('OAT Boxplot')
    # Ground Speed (GS)
    sns.boxplot(x=helicopter_data['cruise_gs_avg'], ax=ax[2, 0])
    ax[2, 0].set_title('Ground Speed (GS) Boxplot')
    # Wind Effect (TAS - GS)
    sns.boxplot(x=helicopter_data['wind_effect'], ax=ax[2, 1])
    ax[2, 1].set_title('Wind Effect (TAS - GS) Boxplot')
    # Cruise Fuel Consumption (kg)
    sns.boxplot(x=helicopter_data['cruise_fuel_kg'], ax=ax[3, 0])
    ax[3, 0].set_title('Cruise Fuel Consumption (kg) Boxplot')
    # Specific Consumption (Fuel/NM)
    sns.boxplot(x=helicopter_data['fuel_per_nm'].dropna(), ax=ax[3, 1])
    ax[3, 1].set_title('Specific Consumption (Fuel/NM) Boxplot')
    # Flight Time (s)
    sns.boxplot(x=helicopter_data['cruise_time_s'], ax=ax[4, 0])
    ax[4, 0].set_title('Flight Time (s) Boxplot')
    # Cruise Distance (NM)
    sns.boxplot(x=helicopter_data['cruise_dist_nm'], ax=ax[4, 1])
    ax[4, 1].set_title('Cruise Distance (NM) Boxplot')
    st.pyplot(fig)

# Comparison between helicopter types
st.title("Comparison Between Helicopter Types")

# Create a DataFrame for comparison
comparison_df = pd.DataFrame()
for helicopter_type in helicopter_types:
    type_data = kpi_df[kpi_df['Type'] == helicopter_type]
    type_stats = {
        'Type': helicopter_type,
        'Number of flights': len(type_data),
        'Average altitude (ft)': type_data['alt_cruise_ft'].mean(),
        'Average IAS (knots)': type_data['cruise_ias_avg'].mean(),
        'Average TQ (%)': type_data['cruise_tq_avg'].mean(),
        'Average GS (knots)': type_data['cruise_gs_avg'].mean(),
        'Average fuel consumption (kg)': type_data['cruise_fuel_kg'].mean(),
        'Average specific consumption (kg/NM)': type_data['fuel_per_nm'].mean(),
        'Average flight time (hours)': type_data['cruise_time_s'].mean() / 3600,
        'Average cruise distance (NM)': type_data['cruise_dist_nm'].mean()
    }
    comparison_df = pd.concat([comparison_df, pd.DataFrame([type_stats])], ignore_index=True)

# Display comparison table
st.write("### Comparison Table")
st.dataframe(comparison_df)

# Comparative visualizations
st.write("### Performance Comparison by Type")

# Average altitude by type
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x='Type', y='Average altitude (ft)', data=comparison_df)
ax.set_title('Average Altitude by Type')
ax.set_ylabel('Altitude (ft)')
st.pyplot(fig)

# Specific consumption by type
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x='Type', y='Average specific consumption (kg/NM)', data=comparison_df)
ax.set_title('Specific Consumption by Type')
ax.set_ylabel('Consumption (kg/NM)')
st.pyplot(fig)

# Average flight time by type
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x='Type', y='Average flight time (hours)', data=comparison_df)
ax.set_title('Average Flight Time by Type')
ax.set_ylabel('Time (hours)')
st.pyplot(fig)

# Average distance by type
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x='Type', y='Average cruise distance (NM)', data=comparison_df)
ax.set_title('Average Cruise Distance by Type')
ax.set_ylabel('Distance (NM)')
st.pyplot(fig)
