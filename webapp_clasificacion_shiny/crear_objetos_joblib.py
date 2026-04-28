# Bloque de importaciones
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Cargar dataset y crear el DataFrame
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)  #Estas son las features
y = pd.Series(wine.target, name="variedad_numerica") 

# Dividimos entre entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Escalar las características
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Ajustar y transformar los datos de entrenamiento
X_test_scaled = scaler.transform(X_test)

# Crear y entrenar el modelo de árbol de decisión
model_DecissionTreeClassifier = DecisionTreeClassifier(max_depth=3, random_state=42)
model_DecissionTreeClassifier.fit(X_train_scaled, y_train)
model_RandomForestClassifier = RandomForestClassifier(n_estimators=290, max_depth=9, random_state=42)
model_RandomForestClassifier.fit(X_train_scaled, y_train)

# Guardar scaler y datos para Shiny App
joblib.dump(scaler, "wine_scaler.joblib")
joblib.dump(X_test_scaled, "wine_X_test_scaled.joblib")
joblib.dump(y_test, "wine_y_test.joblib")
variedades = ["Barolo", "Grignolino", "Barbera"]
joblib.dump(variedades, "wine_variedades.joblib")
caracteristicas = list(X.columns)
joblib.dump(caracteristicas, "wine_caracteristicas.joblib")
joblib.dump(model_DecissionTreeClassifier, "models/wine_DecisionTreeClassifier_model.joblib")
joblib.dump(model_RandomForestClassifier, "models/wine_RandomForestClassifier_model.joblib")