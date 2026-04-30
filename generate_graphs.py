import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# Load and clean data
df = pd.read_csv('/mnt/user-data/uploads/air_quality_index__3_.csv')
df = df.dropna(subset=['pollutant_min','pollutant_max','pollutant_avg'])
df['last_update'] = pd.to_datetime(df['last_update'], format='%d-%m-%Y %H:%M:%S', errors='coerce')
df['AQI_Category'] = df['pollutant_avg'].apply(lambda x: 'High Pollution' if x > 60 else 'Low Pollution')

COLORS = ['#2196F3','#FF5722','#4CAF50','#FFC107','#9C27B0','#00BCD4','#FF9800']
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 150

os_path = '/home/claude'

# 1. Average Pollutant Levels - Bar Chart
fig, ax = plt.subplots(figsize=(10,6))
avg_poll = df.groupby('pollutant_id')['pollutant_avg'].mean().sort_values(ascending=False)
bars = ax.bar(avg_poll.index, avg_poll.values, color=COLORS[:len(avg_poll)], edgecolor='white', linewidth=0.5)
ax.set_title('Average Pollutant Levels Across India', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Pollutant', fontsize=12)
ax.set_ylabel('Average Concentration', fontsize=12)
for bar, val in zip(bars, avg_poll.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val:.1f}', ha='center', va='bottom', fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph1_avg_pollutants.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 1 done")

# 2. Pollution Category Distribution - Pie Chart
fig, ax = plt.subplots(figsize=(8,8))
cat_counts = df['AQI_Category'].value_counts()
wedge_props = dict(width=0.5, edgecolor='white', linewidth=2)
wedges, texts, autotexts = ax.pie(cat_counts.values, labels=cat_counts.index, autopct='%1.1f%%',
    colors=['#2196F3','#FF5722'], wedgeprops=wedge_props, startangle=90, textprops={'fontsize':13})
for autotext in autotexts:
    autotext.set_fontsize(12)
    autotext.set_fontweight('bold')
ax.set_title('Pollution Category Distribution\n(High vs Low Pollution)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{os_path}/graph2_pie_category.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 2 done")

# 3. Donut Chart - AQI Category
fig, ax = plt.subplots(figsize=(8,8))
wedge_props = dict(width=0.4, edgecolor='white', linewidth=3)
wedges, texts, autotexts = ax.pie(cat_counts.values, labels=cat_counts.index, autopct='%1.1f%%',
    colors=['#4CAF50','#F44336'], wedgeprops=wedge_props, startangle=90, textprops={'fontsize':13})
for autotext in autotexts:
    autotext.set_fontsize(12); autotext.set_fontweight('bold')
ax.text(0, 0, f'Total\n{len(df):,}\nRecords', ha='center', va='center', fontsize=12, fontweight='bold')
ax.set_title('AQI Category Distribution (Donut Chart)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{os_path}/graph3_donut_category.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 3 done")

# 4. Top 10 Most Polluted Cities - Bar Chart
fig, ax = plt.subplots(figsize=(12,6))
city_avg = df.groupby('city')['pollutant_avg'].mean().sort_values(ascending=False).head(10)
colors_gradient = plt.cm.Reds(np.linspace(0.4, 0.9, len(city_avg)))[::-1]
bars = ax.bar(city_avg.index, city_avg.values, color=colors_gradient, edgecolor='white')
ax.set_title('Top 10 Most Polluted Cities (by Avg Pollutant Level)', fontsize=14, fontweight='bold')
ax.set_xlabel('City', fontsize=12); ax.set_ylabel('Average Pollutant Level', fontsize=12)
plt.xticks(rotation=30, ha='right', fontsize=10)
for bar, val in zip(bars, city_avg.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val:.1f}', ha='center', va='bottom', fontsize=9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph4_top10_cities.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 4 done")

# 5. Scatter Plot: pollutant_min vs pollutant_max
fig, ax = plt.subplots(figsize=(10,7))
scatter = ax.scatter(df['pollutant_min'], df['pollutant_max'], 
    c=df['pollutant_avg'], cmap='YlOrRd', alpha=0.6, s=30, edgecolors='none')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Average Pollutant Level', fontsize=11)
ax.set_title('Min vs Max Pollutant Levels', fontsize=14, fontweight='bold')
ax.set_xlabel('Pollutant Min', fontsize=12); ax.set_ylabel('Pollutant Max', fontsize=12)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph5_scatter_min_max.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 5 done")

# 6. Scatter plot: pollutant_avg by pollutant_id (colored)
fig, ax = plt.subplots(figsize=(11,7))
pollutants = df['pollutant_id'].unique()
for i, poll in enumerate(pollutants):
    sub = df[df['pollutant_id']==poll]
    ax.scatter(sub['pollutant_min'], sub['pollutant_avg'], label=poll, 
               color=COLORS[i % len(COLORS)], alpha=0.5, s=25, edgecolors='none')
ax.set_title('Min Pollutant Level vs Avg Level by Pollutant Type', fontsize=13, fontweight='bold')
ax.set_xlabel('Min Pollutant Level', fontsize=12); ax.set_ylabel('Average Pollutant Level', fontsize=12)
ax.legend(title='Pollutant', fontsize=9, title_fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph6_scatter_by_pollutant.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 6 done")

# 7. Correlation Heatmap
fig, ax = plt.subplots(figsize=(8,6))
num_cols = ['pollutant_min','pollutant_max','pollutant_avg','latitude','longitude']
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, 
            linewidths=0.5, square=True, cbar_kws={'shrink':0.8},
            annot_kws={'size':11, 'weight':'bold'})
ax.set_title('Correlation Heatmap of Numerical Features', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{os_path}/graph7_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 7 done")

# 8. Boxplot: Pollutant avg by pollutant type
fig, ax = plt.subplots(figsize=(11,6))
poll_data = [df[df['pollutant_id']==p]['pollutant_avg'].values for p in df['pollutant_id'].unique()]
bp = ax.boxplot(poll_data, labels=df['pollutant_id'].unique(), patch_artist=True, 
                medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], COLORS):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_title('Distribution of Average Pollutant Levels by Pollutant Type', fontsize=13, fontweight='bold')
ax.set_xlabel('Pollutant Type', fontsize=12); ax.set_ylabel('Average Pollutant Level', fontsize=12)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph8_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 8 done")

# 9. Pair Plot
pair_df = df[['pollutant_min','pollutant_max','pollutant_avg']].sample(min(500, len(df)), random_state=42)
fig = sns.pairplot(pair_df, diag_kind='hist', plot_kws={'alpha':0.4, 'color':'#2196F3', 's':15},
                   diag_kws={'color':'#2196F3', 'bins':20})
fig.figure.suptitle('Pair Plot: Min, Max and Avg Pollutant Levels', y=1.02, fontsize=13, fontweight='bold')
fig.savefig(f'{os_path}/graph9_pairplot.png', dpi=120, bbox_inches='tight')
plt.close()
print("Graph 9 done")

# 10. Actual vs Predicted (Linear Regression)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['pollutant_encoded'] = le.fit_transform(df['pollutant_id'])
X = df[['pollutant_min','pollutant_max','pollutant_encoded']]
y = df['pollutant_avg']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

fig, ax = plt.subplots(figsize=(9,7))
ax.scatter(y_test, y_pred, alpha=0.4, color='#2196F3', s=25, edgecolors='none')
mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
ax.plot([mn,mx],[mn,mx], 'r--', linewidth=2, label='Perfect Prediction')
ax.set_title(f'Actual vs Predicted Pollutant Average\n(R² = {r2:.4f})', fontsize=13, fontweight='bold')
ax.set_xlabel('Actual Pollutant Avg', fontsize=12); ax.set_ylabel('Predicted Pollutant Avg', fontsize=12)
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph10_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Graph 10 done | R2={r2:.4f}")

# 11. Feature Importance
coefs = pd.Series(model.coef_, index=['pollutant_min','pollutant_max','pollutant_encoded'])
fig, ax = plt.subplots(figsize=(8,5))
colors_feat = ['#4CAF50' if v > 0 else '#F44336' for v in coefs.values]
bars = ax.bar(coefs.index, coefs.values, color=colors_feat, edgecolor='white')
ax.set_title('Feature Importance (Linear Regression Coefficients)', fontsize=13, fontweight='bold')
ax.set_xlabel('Feature', fontsize=12); ax.set_ylabel('Coefficient Value', fontsize=12)
ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
for bar, val in zip(bars, coefs.values):
    ax.text(bar.get_x()+bar.get_width()/2, val+(0.002 if val>0 else -0.002),
            f'{val:.4f}', ha='center', va='bottom' if val>0 else 'top', fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph11_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 11 done")

# 12. Number of Records by Pollutant Type
fig, ax = plt.subplots(figsize=(10,6))
poll_counts = df['pollutant_id'].value_counts()
bars = ax.bar(poll_counts.index, poll_counts.values, color=COLORS[:len(poll_counts)], edgecolor='white')
ax.set_title('Number of Records by Pollutant Type', fontsize=14, fontweight='bold')
ax.set_xlabel('Pollutant Type', fontsize=12); ax.set_ylabel('Number of Records', fontsize=12)
for bar, val in zip(bars, poll_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, str(val), ha='center', va='bottom', fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph12_records_by_pollutant.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 12 done")

# 13. Pollutant distribution across States (top 8 states grouped bar)
fig, ax = plt.subplots(figsize=(14,7))
top_states = df.groupby('state')['pollutant_avg'].mean().sort_values(ascending=False).head(8).index
sub = df[df['state'].isin(top_states)]
pivot = sub.groupby(['state','pollutant_id'])['pollutant_avg'].mean().unstack(fill_value=0)
pivot.plot(kind='bar', ax=ax, color=COLORS[:len(pivot.columns)], edgecolor='white', width=0.75)
ax.set_title('Average Pollutant Level by State (Top 8 Most Polluted)', fontsize=13, fontweight='bold')
ax.set_xlabel('State', fontsize=12); ax.set_ylabel('Average Pollutant Level', fontsize=12)
plt.xticks(rotation=30, ha='right', fontsize=9)
ax.legend(title='Pollutant', fontsize=9, title_fontsize=10, loc='upper right')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph13_state_pollutant_grouped.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 13 done")

# 14. Pollution Category by State (stacked bar, top 10)
fig, ax = plt.subplots(figsize=(13,7))
top10_states = df.groupby('state').size().sort_values(ascending=False).head(10).index
sub = df[df['state'].isin(top10_states)]
cat_state = sub.groupby(['state','AQI_Category']).size().unstack(fill_value=0)
cat_state.plot(kind='bar', stacked=True, ax=ax, color=['#4CAF50','#F44336'], edgecolor='white')
ax.set_title('Pollution Category by State (Top 10 States)', fontsize=13, fontweight='bold')
ax.set_xlabel('State', fontsize=12); ax.set_ylabel('Number of Records', fontsize=12)
plt.xticks(rotation=30, ha='right', fontsize=9)
ax.legend(title='AQI Category', fontsize=10, title_fontsize=11)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{os_path}/graph14_category_by_state.png', dpi=150, bbox_inches='tight')
plt.close()
print("Graph 14 done")

print("\nAll graphs generated successfully!")
corr, p_value = pearsonr(df['pollutant_min'], df['pollutant_avg'])

print("\n--- Hypothesis Test (Pearson Correlation) ---")
print("Correlation coefficient:", corr)
print("P-value:", p_value)

alpha = 0.05

if p_value < alpha:
    print("Reject Null Hypothesis (H0)")
    print("=> Significant relationship exists")
else:
    print("Fail to Reject Null Hypothesis (H0)")
    print("=> No significant relationship")
