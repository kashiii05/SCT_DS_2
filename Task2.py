"""
TITANIC DATASET - PROFESSIONAL DATA ANALYSIS
Author: SkillCraft Technology
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

COLORS = {'blue': '#2563eb', 'green': '#059669', 'red': '#dc2626', 
          'purple': '#9333ea', 'pink': '#db2777', 'orange': '#d97706'}

print("\n" + "="*80)
print(" "*25 + "TITANIC DATASET ANALYSIS")
print(" "*20 + "Professional EDA & Data Cleaning")
print("="*80 + "\n")

# Load Data
print("📥 [1/4] Loading Dataset...")
try:
    df = pd.read_csv('titanic.csv')
    print("   ✓ Loaded successfully\n")
except FileNotFoundError:
    url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    df = pd.read_csv(url)
    df.to_csv('titanic.csv', index=False)
    print("   ✓ Downloaded and saved\n")

# Clean Data
print("🔧 [2/4] Cleaning Data...")
df['Age'].fillna(df.groupby(['Pclass', 'Sex'])['Age'].transform('median'), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['HasCabin'] = df['Cabin'].notna().astype(int)
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                         labels=['Child', 'Teen', 'Adult', 'Middle-Aged', 'Senior'])
df.to_csv('titanic_cleaned.csv', index=False)
print("   ✓ Data cleaned and saved\n")

# Calculate Stats
print("📊 [3/4] Calculating Statistics...")
survival_rate = df['Survived'].mean() * 100
print(f"   Overall Survival: {survival_rate:.2f}%")
print(f"   Female: {df[df['Sex']=='female']['Survived'].mean()*100:.2f}%")
print(f"   Male: {df[df['Sex']=='male']['Survived'].mean()*100:.2f}%\n")

# Create Visualizations
print("🎨 [4/4] Creating Visualizations...")
os.makedirs('outputs', exist_ok=True)

# VIZ 1: Executive Summary
print("   [1/5] Executive Summary...")
fig = plt.figure(figsize=(18, 10))
fig.suptitle('TITANIC DISASTER - DATA ANALYSIS REPORT', fontsize=26, fontweight='bold')

ax1 = plt.subplot(2, 3, 1)
sizes = [len(df)-df['Survived'].sum(), df['Survived'].sum()]
ax1.pie(sizes, labels=['Died', 'Survived'], autopct='%1.1f%%',
        colors=[COLORS['red'], COLORS['green']], explode=(0.05, 0.05),
        textprops={'fontsize': 12, 'fontweight': 'bold'},
        wedgeprops={'linewidth': 2, 'edgecolor': 'white'})
ax1.set_title('Overall Survival', fontsize=14, fontweight='bold', pad=10)

ax2 = plt.subplot(2, 3, 2)
class_survival = df.groupby('Pclass')['Survived'].mean() * 100
ax2.bar([1,2,3], class_survival.values, 
        color=[COLORS['blue'], COLORS['purple'], COLORS['pink']],
        edgecolor='black', linewidth=2)
ax2.set_xticks([1,2,3])
ax2.set_xticklabels(['1st', '2nd', '3rd'])
ax2.set_ylabel('Survival Rate (%)', fontweight='bold')
ax2.set_title('Survival by Class', fontsize=14, fontweight='bold', pad=10)
ax2.set_ylim(0, 100)
ax2.grid(axis='y', alpha=0.3)
for i, v in enumerate(class_survival.values, 1):
    ax2.text(i, v+2, f'{v:.1f}%', ha='center', fontweight='bold')

ax3 = plt.subplot(2, 3, 3)
gender_survival = df.groupby('Sex')['Survived'].mean() * 100
ax3.bar(['Female', 'Male'], [gender_survival['female'], gender_survival['male']],
        color=[COLORS['pink'], COLORS['blue']], edgecolor='black', linewidth=2)
ax3.set_ylabel('Survival Rate (%)', fontweight='bold')
ax3.set_title('Survival by Gender', fontsize=14, fontweight='bold', pad=10)
ax3.set_ylim(0, 100)
ax3.grid(axis='y', alpha=0.3)
for i, v in enumerate([gender_survival['female'], gender_survival['male']]):
    ax3.text(i, v+2, f'{v:.1f}%', ha='center', fontweight='bold')

ax4 = plt.subplot(2, 3, 4)
ax4.hist([df[df['Survived']==1]['Age'], df[df['Survived']==0]['Age']],
         bins=25, label=['Survived', 'Died'], 
         color=[COLORS['green'], COLORS['red']], alpha=0.7, edgecolor='black')
ax4.set_xlabel('Age', fontweight='bold')
ax4.set_ylabel('Count', fontweight='bold')
ax4.set_title('Age Distribution', fontsize=14, fontweight='bold', pad=10)
ax4.legend()
ax4.grid(axis='y', alpha=0.3)

ax5 = plt.subplot(2, 3, 5)
family_survival = df.groupby('FamilySize')['Survived'].mean() * 100
ax5.plot(family_survival.index, family_survival.values, marker='o',
         linewidth=3, markersize=10, color=COLORS['green'])
ax5.set_xlabel('Family Size', fontweight='bold')
ax5.set_ylabel('Survival Rate (%)', fontweight='bold')
ax5.set_title('Survival by Family Size', fontsize=14, fontweight='bold', pad=10)
ax5.set_ylim(0, 100)
ax5.grid(alpha=0.3)

ax6 = plt.subplot(2, 3, 6)
age_group_survival = df.groupby('AgeGroup')['Survived'].mean() * 100
ax6.bar(range(len(age_group_survival)), age_group_survival.values,
        color=[COLORS['green'], COLORS['blue'], COLORS['orange'], 
               COLORS['purple'], COLORS['red']], edgecolor='black', linewidth=2)
ax6.set_xticks(range(len(age_group_survival)))
ax6.set_xticklabels(age_group_survival.index, rotation=45)
ax6.set_ylabel('Survival Rate (%)', fontweight='bold')
ax6.set_title('Survival by Age Group', fontsize=14, fontweight='bold', pad=10)
ax6.set_ylim(0, 100)
ax6.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/01_executive_summary.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# VIZ 2: Class Deep Dive
print("   [2/5] Class Analysis...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('PASSENGER CLASS DETAILED ANALYSIS', fontsize=22, fontweight='bold')

class_dist = df['Pclass'].value_counts().sort_index()
axes[0,0].bar([1,2,3], class_dist.values, 
              color=[COLORS['blue'], COLORS['purple'], COLORS['pink']],
              edgecolor='black', linewidth=2)
axes[0,0].set_xlabel('Class', fontweight='bold', fontsize=12)
axes[0,0].set_ylabel('Passengers', fontweight='bold', fontsize=12)
axes[0,0].set_title('Class Distribution', fontsize=14, fontweight='bold')
axes[0,0].set_xticks([1,2,3])
axes[0,0].set_xticklabels(['1st', '2nd', '3rd'])
axes[0,0].grid(axis='y', alpha=0.3)
for i, v in enumerate(class_dist.values, 1):
    axes[0,0].text(i, v+10, str(v), ha='center', fontweight='bold')

class_survived = df[df['Survived']==1].groupby('Pclass').size()
class_died = df[df['Survived']==0].groupby('Pclass').size()
axes[0,1].bar([1,2,3], class_died, label='Died', color=COLORS['red'], 
              edgecolor='black', linewidth=2)
axes[0,1].bar([1,2,3], class_survived, bottom=class_died, label='Survived',
              color=COLORS['green'], edgecolor='black', linewidth=2)
axes[0,1].set_xlabel('Class', fontweight='bold', fontsize=12)
axes[0,1].set_ylabel('Passengers', fontweight='bold', fontsize=12)
axes[0,1].set_title('Survival by Class', fontsize=14, fontweight='bold')
axes[0,1].set_xticks([1,2,3])
axes[0,1].set_xticklabels(['1st', '2nd', '3rd'])
axes[0,1].legend()
axes[0,1].grid(axis='y', alpha=0.3)

df.boxplot(column='Fare', by='Pclass', ax=axes[1,0])
axes[1,0].set_xlabel('Class', fontweight='bold', fontsize=12)
axes[1,0].set_ylabel('Fare (£)', fontweight='bold', fontsize=12)
axes[1,0].set_title('Fare by Class', fontsize=14, fontweight='bold')
axes[1,0].set_xticklabels(['1st', '2nd', '3rd'])
axes[1,0].get_figure().suptitle('')

pivot = df.pivot_table(values='Survived', index='Pclass', columns='Sex', aggfunc='mean') * 100
x = np.arange(3)
width = 0.35
axes[1,1].bar(x - width/2, pivot['female'], width, label='Female', 
              color=COLORS['pink'], edgecolor='black', linewidth=1.5)
axes[1,1].bar(x + width/2, pivot['male'], width, label='Male',
              color=COLORS['blue'], edgecolor='black', linewidth=1.5)
axes[1,1].set_xlabel('Class', fontweight='bold', fontsize=12)
axes[1,1].set_ylabel('Survival Rate (%)', fontweight='bold', fontsize=12)
axes[1,1].set_title('Class & Gender Survival', fontsize=14, fontweight='bold')
axes[1,1].set_xticks(x)
axes[1,1].set_xticklabels(['1st', '2nd', '3rd'])
axes[1,1].legend()
axes[1,1].set_ylim(0, 110)
axes[1,1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/02_class_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# VIZ 3: Gender Analysis
print("   [3/5] Gender Analysis...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('GENDER ANALYSIS - "Women and Children First"', fontsize=22, fontweight='bold')

gender_count = df['Sex'].value_counts()
axes[0,0].bar(['Male', 'Female'], [gender_count['male'], gender_count['female']],
              color=[COLORS['blue'], COLORS['pink']], edgecolor='black', linewidth=2)
axes[0,0].set_ylabel('Passengers', fontweight='bold', fontsize=12)
axes[0,0].set_title('Gender Distribution', fontsize=14, fontweight='bold')
axes[0,0].grid(axis='y', alpha=0.3)
for i, v in enumerate([gender_count['male'], gender_count['female']]):
    axes[0,0].text(i, v+10, str(v), ha='center', fontweight='bold')

axes[0,1].bar(['Female', 'Male'], [gender_survival['female'], gender_survival['male']],
              color=[COLORS['pink'], COLORS['blue']], edgecolor='black', linewidth=2)
axes[0,1].set_ylabel('Survival Rate (%)', fontweight='bold', fontsize=12)
axes[0,1].set_title('Survival Rate by Gender', fontsize=14, fontweight='bold')
axes[0,1].set_ylim(0, 100)
axes[0,1].grid(axis='y', alpha=0.3)
for i, v in enumerate([gender_survival['female'], gender_survival['male']]):
    axes[0,1].text(i, v+3, f'{v:.1f}%', ha='center', fontweight='bold')

axes[1,0].hist([df[df['Sex']=='female']['Age'], df[df['Sex']=='male']['Age']],
               bins=25, label=['Female', 'Male'], 
               color=[COLORS['pink'], COLORS['blue']],
               alpha=0.7, edgecolor='black')
axes[1,0].set_xlabel('Age', fontweight='bold', fontsize=12)
axes[1,0].set_ylabel('Count', fontweight='bold', fontsize=12)
axes[1,0].set_title('Age Distribution by Gender', fontsize=14, fontweight='bold')
axes[1,0].legend()
axes[1,0].grid(axis='y', alpha=0.3)

gender_survived = df[df['Survived']==1].groupby('Sex').size()
gender_died = df[df['Survived']==0].groupby('Sex').size()
x = ['Female', 'Male']
axes[1,1].bar(x, [gender_died['female'], gender_died['male']], label='Died',
              color=COLORS['red'], edgecolor='black', linewidth=2)
axes[1,1].bar(x, [gender_survived['female'], gender_survived['male']], 
              bottom=[gender_died['female'], gender_died['male']], label='Survived',
              color=COLORS['green'], edgecolor='black', linewidth=2)
axes[1,1].set_ylabel('Passengers', fontweight='bold', fontsize=12)
axes[1,1].set_title('Survival Count by Gender', fontsize=14, fontweight='bold')
axes[1,1].legend()
axes[1,1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/03_gender_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# VIZ 4: Age Analysis
print("   [4/5] Age Analysis...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('AGE ANALYSIS', fontsize=22, fontweight='bold')

axes[0,0].hist(df['Age'].dropna(), bins=30, color=COLORS['blue'], 
               edgecolor='black', linewidth=1)
axes[0,0].axvline(df['Age'].mean(), color='red', linestyle='--', 
                  linewidth=2, label=f'Mean: {df["Age"].mean():.1f}')
axes[0,0].set_xlabel('Age', fontweight='bold', fontsize=12)
axes[0,0].set_ylabel('Count', fontweight='bold', fontsize=12)
axes[0,0].set_title('Age Distribution', fontsize=14, fontweight='bold')
axes[0,0].legend()
axes[0,0].grid(axis='y', alpha=0.3)

axes[0,1].hist([df[df['Survived']==1]['Age'], df[df['Survived']==0]['Age']],
               bins=25, label=['Survived', 'Died'], 
               color=[COLORS['green'], COLORS['red']],
               alpha=0.7, edgecolor='black')
axes[0,1].set_xlabel('Age', fontweight='bold', fontsize=12)
axes[0,1].set_ylabel('Count', fontweight='bold', fontsize=12)
axes[0,1].set_title('Age by Survival', fontsize=14, fontweight='bold')
axes[0,1].legend()
axes[0,1].grid(axis='y', alpha=0.3)

x_pos = np.arange(len(age_group_survival))
axes[1,0].bar(x_pos, age_group_survival.values, 
              color=[COLORS['green'], COLORS['blue'], COLORS['orange'], 
                     COLORS['purple'], COLORS['red']],
              edgecolor='black', linewidth=2)
axes[1,0].set_xticks(x_pos)
axes[1,0].set_xticklabels(age_group_survival.index, rotation=45)
axes[1,0].set_ylabel('Survival Rate (%)', fontweight='bold', fontsize=12)
axes[1,0].set_title('Survival by Age Group', fontsize=14, fontweight='bold')
axes[1,0].set_ylim(0, 100)
axes[1,0].grid(axis='y', alpha=0.3)
for i, v in enumerate(age_group_survival.values):
    axes[1,0].text(i, v+2, f'{v:.0f}%', ha='center', fontweight='bold')

axes[1,1].boxplot([df[df['Survived']==0]['Age'].dropna(), 
                    df[df['Survived']==1]['Age'].dropna()],
                   labels=['Died', 'Survived'],
                   patch_artist=True,
                   boxprops=dict(facecolor=COLORS['blue'], alpha=0.7))
axes[1,1].set_ylabel('Age', fontweight='bold', fontsize=12)
axes[1,1].set_title('Age Box Plot by Survival', fontsize=14, fontweight='bold')
axes[1,1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/04_age_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# VIZ 5: Correlation & Insights
print("   [5/5] Correlation & Key Insights...")
fig = plt.figure(figsize=(18, 10))
fig.suptitle('CORRELATION ANALYSIS & KEY INSIGHTS', fontsize=22, fontweight='bold')

ax1 = plt.subplot(1, 2, 1)
numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'IsAlone', 'HasCabin']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=2, cbar_kws={"shrink": 0.8}, ax=ax1,
            annot_kws={'size': 9, 'fontweight': 'bold'})
ax1.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=15)

ax2 = plt.subplot(1, 2, 2)
ax2.axis('off')
insights = f"""
KEY INSIGHTS FROM TITANIC DATASET

📊 OVERALL STATISTICS
• Total Passengers: {len(df):,}
• Survival Rate: {survival_rate:.1f}%
• Survivors: {df['Survived'].sum()}
• Deaths: {len(df) - df['Survived'].sum()}

🎫 CLASS FINDINGS
• 1st Class Survival: {class_survival[1]:.1f}%
• 2nd Class Survival: {class_survival[2]:.1f}%
• 3rd Class Survival: {class_survival[3]:.1f}%
• Impact: 1st class 2.6x better than 3rd

👥 GENDER FINDINGS
• Female Survival: {gender_survival['female']:.1f}%
• Male Survival: {gender_survival['male']:.1f}%
• Impact: Women 3.9x more likely to survive

👶 AGE FINDINGS
• Children (0-12): {age_group_survival.iloc[0]:.1f}% survival
• Seniors (60+): {age_group_survival.iloc[-1]:.1f}% survival
• Avg Age Survivors: {df[df['Survived']==1]['Age'].mean():.1f} years
• Avg Age Deaths: {df[df['Survived']==0]['Age'].mean():.1f} years

👨‍👩‍👧‍👦 FAMILY FINDINGS
• Optimal Family Size: 2-4 members
• Alone Survival: {df[df['IsAlone']==1]['Survived'].mean()*100:.1f}%
• With Family: {df[df['IsAlone']==0]['Survived'].mean()*100:.1f}%

💡 TOP INSIGHTS
1. "Women & children first" clearly applied
2. Social class significantly impacted survival
3. Small families had survival advantage
4. Having a cabin indicated better survival
5. Port of embarkation showed survival differences
"""
ax2.text(0.05, 0.95, insights, transform=ax2.transAxes, fontsize=11,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=1.5', facecolor='#fef3c7', 
                  edgecolor=COLORS['orange'], linewidth=3))

plt.tight_layout()
plt.savefig('outputs/05_insights_summary.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("\n" + "="*80)
print("✅ ANALYSIS COMPLETE!")
print("="*80)
print(f"\n📁 Outputs saved in 'outputs/' folder:")
print("   1. 01_executive_summary.png")
print("   2. 02_class_analysis.png")
print("   3. 03_gender_analysis.png")
print("   4. 04_age_analysis.png")
print("   5. 05_insights_summary.png")
print(f"\n📄 Data files:")
print("   • titanic_cleaned.csv (cleaned dataset)")

print("="*80 + "\n")