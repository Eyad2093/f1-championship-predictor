import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Load data
try:
    df = pd.read_csv('F1dataset.csv')
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    # Handle missing laps
    df['laps'] = df['laps'].fillna(df['laps'].median())
    # Drop duplicates
    df = df.drop_duplicates()
except Exception as e:
    print(f"Error loading csv: {e}")
    exit()

# Feature Engineering
# 1. Championship winners
championship_data = df.groupby(['year', 'team']).size().reset_index(name='wins')
championship_winners = championship_data.loc[championship_data.groupby('year')['wins'].idxmax()]

# 2. Team stats
team_yearly_stats = df.groupby(['year', 'team']).agg({
    'winner_name': 'count',
    'grand_prix': 'count'
}).reset_index()
team_yearly_stats.columns = ['year', 'team', 'wins', 'races']
team_yearly_stats['win_rate'] = team_yearly_stats['wins'] / team_yearly_stats['races']

# 3. Lag features
team_yearly_stats = team_yearly_stats.sort_values(['team', 'year'])
team_yearly_stats['prev_year_wins'] = team_yearly_stats.groupby('team')['wins'].shift(1).fillna(0)
team_yearly_stats['momentum'] = team_yearly_stats['wins'] - team_yearly_stats['prev_year_wins']

# 4. Target variable
championship_winners_list = championship_winners[['year', 'team']].copy()
championship_winners_list['is_champion'] = 1

team_yearly_stats = team_yearly_stats.merge(
    championship_winners_list[['year', 'team', 'is_champion']], 
    on=['year', 'team'], 
    how='left'
)
team_yearly_stats['is_champion'] = team_yearly_stats['is_champion'].fillna(0)

# Split Data
split_year = team_yearly_stats['year'].max() - 5
train_data = team_yearly_stats[team_yearly_stats['year'] <= split_year].copy()
test_data = team_yearly_stats[team_yearly_stats['year'] > split_year].copy()

feature_columns = ['wins', 'races', 'win_rate', 'prev_year_wins', 'momentum']
target_column = 'is_champion'

X_train = train_data[feature_columns]
y_train = train_data[target_column]
X_test = test_data[feature_columns]
y_test = test_data[target_column]

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5)
}

print(f"Training Data Size: {len(X_train)}")
print(f"Test Data Size: {len(X_test)}")
print("-" * 50)

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\nModel: {name}")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Not Champion', 'Champion']))
    print("-" * 50)
