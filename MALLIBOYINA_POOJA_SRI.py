# -------------------------------------------------------
# Netflix Dataset Analysis - Problem Statement 1
# Enhanced for Strategic Insights
# -------------------------------------------------------

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Setup visualization style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12,6)

# -------------------------------------------------------
# 2. Load Dataset
# -------------------------------------------------------
df = pd.read_csv("Netflix Dataset.csv")

# Quick look at dataset
print("Shape of Dataset:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing Values:\n", df.isnull().sum())

# -------------------------------------------------------
# 3. Data Cleaning
# -------------------------------------------------------

# Convert Release_Date to datetime
df['Release_Date'] = pd.to_datetime(df['Release_Date'], errors='coerce')

# Extract Year
df['Year'] = df['Release_Date'].dt.year

# Handle missing values
df['Director'] = df['Director'].fillna("Unknown")
df['Cast'] = df['Cast'].fillna("Unknown")
df['Country'] = df['Country'].fillna("Unknown")
df['Rating'] = df['Rating'].fillna("Not Rated")

# Extract Main Genre (first genre listed in 'Type')
df['Main_Genre'] = df['Type'].apply(lambda x: x.split(",")[0].strip() if pd.notnull(x) else "Unknown")

# Handle multiple countries: split and explode
df['Country_List'] = df['Country'].apply(lambda x: [c.strip() for c in x.split(",")])
df_expanded = df.explode('Country_List')  # Each country gets its own row for counting

# -------------------------------------------------------
# 4. Exploratory Data Analysis (EDA)
# -------------------------------------------------------

# Count of Movies vs TV Shows
print("\nCategory Distribution:\n", df['Category'].value_counts())

# Top Countries
top_countries = df_expanded['Country_List'].value_counts().head(10)
print("\nTop 10 Countries by Content Count:\n", top_countries)

# Dataset span (years)
print("\nDataset covers years from", df['Year'].min(), "to", df['Year'].max())

# Summary Table: Movies vs TV Shows per Year
category_year_summary = df.groupby(['Year','Category']).size().unstack(fill_value=0)
print("\nMovies vs TV Shows per Year:\n", category_year_summary)

# Summary Table: Top Genres
top_genres = df['Main_Genre'].value_counts().head(10)
print("\nTop 10 Genres:\n", top_genres)

# Rating distribution
rating_summary = df['Rating'].value_counts()
print("\nRating Distribution:\n", rating_summary)

# -------------------------------------------------------
# 5. Analysis & Visualizations
# -------------------------------------------------------

# 1. Line Chart – Movies vs. TV Shows released per year
content_trend = df.groupby(['Year', 'Category']).size().reset_index(name='Count')
sns.lineplot(data=content_trend, x='Year', y='Count', hue='Category', marker='o')
plt.title("Movies vs TV Shows Released per Year")
plt.xlabel("Year")
plt.ylabel("Count")
plt.show()

# 2. Bar Chart – Top 10 Genres
sns.barplot(x=top_genres.values, y=top_genres.index, palette="viridis")
plt.title("Top 10 Genres on Netflix")
plt.xlabel("Number of Titles")
plt.ylabel("Genre")
plt.show()

# 3. Stacked Bar Chart – Movies vs TV Shows per Top 10 Countries
country_data = df_expanded[df_expanded['Country_List'].isin(top_countries.index)]
stacked = country_data.groupby(['Country_List','Category']).size().unstack(fill_value=0)
stacked.plot(kind='bar', stacked=True, figsize=(12,6), colormap="tab20")
plt.title("Movies vs TV Shows by Country (Top 10 Countries)")
plt.xlabel("Country")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()

# 4. Choropleth Map – Country-wise Content
country_counts = df_expanded['Country_List'].value_counts().reset_index()
country_counts.columns = ['Country', 'Count']
fig = px.choropleth(country_counts, locations="Country", locationmode="country names",
                    color="Count", hover_name="Country",
                    color_continuous_scale="viridis", title="Netflix Content by Country")
fig.show()

# 5. Trend Line – Growth of Popular Genres Over Time
popular_genres = df['Main_Genre'].value_counts().head(5).index
genre_trends = df[df['Main_Genre'].isin(popular_genres)].groupby(['Year','Main_Genre']).size().reset_index(name='Count')
sns.lineplot(data=genre_trends, x='Year', y='Count', hue='Main_Genre', marker="o")
plt.title("Trend of Popular Genres Over Time")
plt.xlabel("Year")
plt.ylabel("Number of Titles")
plt.legend(title="Genre")
plt.show()

# 6. Rating Distribution by Category
rating_category = df.groupby(['Category','Rating']).size().unstack(fill_value=0)
print("\nRating Distribution by Category:\n", rating_category)

# Optional: Plot Rating Distribution
rating_category.plot(kind='bar', stacked=True, figsize=(12,6), colormap="Set2")
plt.title("Rating Distribution by Category")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.show()

# -------------------------------------------------------
# 6. Strategic Insights (Printed)
# -------------------------------------------------------
print("\n--- Strategic Insights ---")
# Movies vs TV Shows
if category_year_summary['Movie'].sum() > category_year_summary['TV Show'].sum():
    print("Overall, Movies dominate the Netflix catalog over TV Shows.")
else:
    print("Overall, TV Shows dominate the Netflix catalog over Movies.")

# Popular genres
print(f"The top 5 genres are: {', '.join(popular_genres)}")
print("These genres are likely key for attracting viewers and should be prioritized in content strategy.")

# Country contributions
print(f"Top countries producing content are: {', '.join(top_countries.index)}")
print("Netflix may focus on expanding content in underrepresented countries to increase global reach.")

# Ratings insight
print("Majority of content is rated, but a significant portion is 'Not Rated'. This may impact content discoverability for different age groups.")
