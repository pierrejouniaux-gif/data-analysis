import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Charger et préparer les données
@st.cache_data
def load_data():
    kpi_df = pd.read_csv('qar_leg_kpis.csv', delimiter=';', decimal=',')
    kpi_df['fuel_per_nm'] = kpi_df['cruise_fuel_kg'] / kpi_df['cruise_dist_nm']
    return kpi_df

kpi_df = load_data()

# Sélection du type d'hélicoptère
helicopter_types = kpi_df['Type'].unique()
selected_type = st.sidebar.selectbox('Type d\'hélicoptère', helicopter_types)

# Filtrer les données par type
filtered_df = kpi_df[kpi_df['Type'] == selected_type]

# Sliders pour sélectionner les plages IAS et TQ
ias_min, ias_max = int(filtered_df['cruise_ias_avg'].min()), int(filtered_df['cruise_ias_avg'].max())
tq_min, tq_max = int(filtered_df['cruise_tq_avg'].min()), int(filtered_df['cruise_tq_avg'].max())

selected_ias_range = st.sidebar.slider('Plage IAS (knots)', ias_min, ias_max, (ias_min, ias_max))
selected_tq_range = st.sidebar.slider('Plage TQ (%)', tq_min, tq_max, (tq_min, tq_max))

# Filtrer les données selon les plages sélectionnées
filtered_df = filtered_df[
    (filtered_df['cruise_ias_avg'] >= selected_ias_range[0]) &
    (filtered_df['cruise_ias_avg'] <= selected_ias_range[1]) &
    (filtered_df['cruise_tq_avg'] >= selected_tq_range[0]) &
    (filtered_df['cruise_tq_avg'] <= selected_tq_range[1])
]

# Regrouper par altitude de croisière et calculer la consommation moyenne
altitude_consumption = filtered_df.groupby('alt_cruise_ft').agg({
    'fuel_per_nm': 'mean',
    'cruise_fuel_kg': 'count'
}).rename(columns={'cruise_fuel_kg': 'count'}).reset_index()

# Afficher les résultats
st.title(f'Consommation spécifique (Fuel/NM) pour {selected_type}')
st.write(f'Plage IAS : {selected_ias_range[0]}-{selected_ias_range[1]} knots, Plage TQ : {selected_tq_range[0]}-{selected_tq_range[1]}%')

# Tracer la consommation moyenne par altitude
fig, ax = plt.subplots(figsize=(10, 6))
sns.lineplot(data=altitude_consumption, x='alt_cruise_ft', y='fuel_per_nm', marker='o', ax=ax)
ax.set_title('Consommation moyenne (Fuel/NM) par altitude de croisière')
ax.set_xlabel('Altitude de croisière (ft)')
ax.set_ylabel('Fuel/NM (kg/NM)')
ax.grid(True)
st.pyplot(fig)

# Afficher les données sous forme de tableau
st.subheader('Données détaillées')
st.dataframe(altitude_consumption)
