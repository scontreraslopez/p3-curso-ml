# app.py
import shiny
from shiny import App, render, ui, reactive
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io # Para manejar bytes de la imagen

# --- Carga de datos y modelos pre-entrenados ---
try:
    scaler = joblib.load('wine_scaler.joblib')
    X_test_scaled = joblib.load('wine_X_test_scaled.joblib')
    y_test = joblib.load('wine_y_test.joblib')
    caracteristicas = joblib.load('wine_caracteristicas.joblib') # Nombres de las columnas
    wine_variedades = joblib.load('wine_variedades.joblib') # Nombres de las clases ['Barolo', 'Grignolino', 'Barbera']
    # Cargar modelos pre-entrenados (guardados en script previo)
    models_path = 'models'
    dt_model = joblib.load(os.path.join(models_path, 'wine_DecisionTreeClassifier_model.joblib'))
    rf_model = joblib.load(os.path.join(models_path, 'wine_RandomForestClassifier_model.joblib'))
    models = {"dt": dt_model, "rf": rf_model}

    # Usamos los datos originales para definir los rangos de la UI (más intuitivo)
    from sklearn.datasets import load_wine
    wine_data_orig = load_wine(as_frame=True)
    X_orig = wine_data_orig.data
    min_vals_orig = X_orig.min()
    max_vals_orig = X_orig.max()
    mean_vals_orig = X_orig.mean()

except FileNotFoundError:
    print("Error: Asegúrate de que todos los archivos .joblib existen.")
    print("Ejecuta primero 'crear_objetos_joblib.py' para generar estos archivos.")
    exit()
except Exception as e:
    print(f"Error al cargar los archivos .joblib: {e}")
    exit()

# --- Definición de la Interfaz de Usuario (UI) ---
app_ui = ui.page_fluid( # Quitamos layout_sidebar
    # Encabezado estilizado con Font Awesome
ui.tags.div(
        {"class": "container-fluid", "style": "background-color: black; color: white; padding: 20px; text-align: center; margin-bottom: 20px;"},
        ui.tags.h2(
            {"class": "container-heading"},
            ui.tags.span(
                {"class": "heading_first"},
                ui.tags.i({"class": "fas fa-wine-glass"}), # Icono de copa de vino
                " Clasificador de Variedades de Vino:"
            ),
        ),
        ui.tags.div(
            {"class": "description"},
            ui.tags.p(
                {"style": "font-size: 20px;"},
                "A Machine Learning Web App, Built with Shiny."
            )
        )
    ),

    # Agregar el enlace a Font Awesome en el head
    ui.tags.head(
        ui.tags.link(
            {"rel": "stylesheet", "href": "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/5.15.1/css/all.min.css"}
        )
    ),

    # Modelo Selection ahora está en el flujo principal, antes de las pestañas
    ui.input_radio_buttons(
        "model_select",
        "Selecciona el Modelo:",
        {"dt": "Decision Tree", "rf": "Random Forest"},
        selected="rf",
        inline=True # Para que se muestre horizontalmente
    ),
    ui.hr(), # Separador

    # Pestañas directamente en page_fluid
    ui.navset_tab(
        # --- Pestaña de Predicción ---
        ui.nav_panel("Predicción",
               ui.h3("Introduzca los valores de las características:"),
               # --- Fila 1 de Inputs (4 sliders) ---
               ui.row(
                   ui.column(3, ui.input_slider(
                       "feature_0", caracteristicas[0], # alcohol
                       min=round(min_vals_orig[caracteristicas[0]], 1),
                       max=round(max_vals_orig[caracteristicas[0]], 1),
                       value=round(mean_vals_orig[caracteristicas[0]], 1),
                       step=0.1
                   )),
                   ui.column(3, ui.input_slider(
                       "feature_1", caracteristicas[1], # malic_acid
                       min=round(min_vals_orig[caracteristicas[1]], 1),
                       max=round(max_vals_orig[caracteristicas[1]], 1),
                       value=round(mean_vals_orig[caracteristicas[1]], 1),
                       step=0.1
                   )),
                   ui.column(3, ui.input_slider(
                       "feature_2", caracteristicas[2], # ash
                       min=round(min_vals_orig[caracteristicas[2]], 2),
                       max=round(max_vals_orig[caracteristicas[2]], 2),
                       value=round(mean_vals_orig[caracteristicas[2]], 2),
                       step=0.05
                   )),
                   ui.column(3, ui.input_slider(
                       "feature_3", caracteristicas[3], # alcalinity_of_ash
                       min=round(min_vals_orig[caracteristicas[3]], 1),
                       max=round(max_vals_orig[caracteristicas[3]], 1),
                       value=round(mean_vals_orig[caracteristicas[3]], 1),
                       step=0.5
                   ))
               ),
               # --- Fila 2 de Inputs (3 sliders/select) ---
               ui.row(
                   ui.column(4, ui.input_slider(
                       "feature_4", caracteristicas[4], # magnesium
                       min=int(min_vals_orig[caracteristicas[4]]),
                       max=int(max_vals_orig[caracteristicas[4]]),
                       value=int(mean_vals_orig[caracteristicas[4]]),
                       step=1
                   )),
                   ui.column(4, ui.input_slider(
                       "feature_5", caracteristicas[5], # total_phenols
                       min=round(min_vals_orig[caracteristicas[5]], 1),
                       max=round(max_vals_orig[caracteristicas[5]], 1),
                       value=round(mean_vals_orig[caracteristicas[5]], 1),
                       step=0.1
                   )),
                   # Feature 6: Flavanoids (Select Input)
                   ui.column(4, ui.input_select(
                       "feature_6", caracteristicas[6], # flavanoids
                       # Usar valores numéricos como keys
                        choices={"0.5": "Bajo (<1.0)", "1.75": "Medio (1.0-2.5)", "3.0": "Alto (>2.5)"},
                        selected="1.75"
                   ))
               ),
               # --- Fila 3 de Inputs (3 sliders) ---
               ui.row(
                    ui.column(4, ui.input_slider(
                       "feature_7", caracteristicas[7], # nonflavanoid_phenols
                       min=round(min_vals_orig[caracteristicas[7]], 2),
                       max=round(max_vals_orig[caracteristicas[7]], 2),
                       value=round(mean_vals_orig[caracteristicas[7]], 2),
                       step=0.01
                   )),
                   ui.column(4, ui.input_slider(
                       "feature_8", caracteristicas[8], # proanthocyanins
                       min=round(min_vals_orig[caracteristicas[8]], 1),
                       max=round(max_vals_orig[caracteristicas[8]], 1),
                       value=round(mean_vals_orig[caracteristicas[8]], 1),
                       step=0.1
                   )),
                   ui.column(4, ui.input_slider(
                       "feature_9", caracteristicas[9], # color_intensity
                       min=round(min_vals_orig[caracteristicas[9]], 1),
                       max=round(max_vals_orig[caracteristicas[9]], 1),
                       value=round(mean_vals_orig[caracteristicas[9]], 1),
                       step=0.1
                   ))
               ),
                # --- Fila 4 de Inputs (3 sliders) ---
               ui.row(
                   ui.column(4, ui.input_slider(
                       "feature_10", caracteristicas[10], # hue
                       min=round(min_vals_orig[caracteristicas[10]], 2),
                       max=round(max_vals_orig[caracteristicas[10]], 2),
                       value=round(mean_vals_orig[caracteristicas[10]], 2),
                       step=0.01
                   )),
                   ui.column(4, ui.input_slider(
                       "feature_11", caracteristicas[11], # od280/od315...
                       min=round(min_vals_orig[caracteristicas[11]], 2),
                       max=round(max_vals_orig[caracteristicas[11]], 2),
                       value=round(mean_vals_orig[caracteristicas[11]], 2),
                       step=0.05
                   )),
                   ui.column(4, ui.input_slider(
                       "feature_12", caracteristicas[12], # proline
                       min=int(min_vals_orig[caracteristicas[12]]),
                       max=int(max_vals_orig[caracteristicas[12]]),
                       value=int(mean_vals_orig[caracteristicas[12]]),
                       step=10
                   ))
               ),
               ui.hr(), # Separador antes de la salida
               ui.h3("Resultado de la Predicción"),
               ui.output_text_verbatim("prediction_output", placeholder=True),
               # Estilo para la salida
               ui.tags.style("""
                   #prediction_output {
                       font-size: 1.5em;
                       font-weight: bold;
                       margin-top: 20px;
                       background-color: #f0f0f0;
                       padding: 15px;
                       border-radius: 5px;
                   }
               """)
        ), # Fin ui.nav("Predicción")

        # --- Pestaña de Métricas del Modelo ---
        # (Esta pestaña no cambia su contenido interno)
        ui.nav_panel("Métricas del Modelo Seleccionado",
               ui.p("Las métricas se calculan sobre un conjunto de datos de test predefinido."),
               ui.h4("Precisión (Accuracy)"),
               ui.output_text("accuracy_output"),
               ui.h4("Informe de Clasificación"),
               ui.output_text_verbatim("class_report_output", placeholder=True),
               ui.h4("Matriz de Confusión"),
               ui.output_plot("confusion_matrix_plot"),
               ui.h4("Importancia de las Características"),
               ui.output_plot("feature_importance_plot")
        ) # Fin ui.nav("Métricas...")
    ) # Fin ui.navset_tab
) # Fin ui.page_fluid

# --- Definición de la Lógica del Servidor ---
# (Gestión robusta de tipos en get_input_features para convertir los valores recibidos a un array numpy)
def server(input: shiny.Inputs, output: shiny.Outputs, session: shiny.Session):

    @reactive.Calc
    def get_input_features():
        """ Recoge los valores de entrada del usuario y los devuelve como un array numpy. """
        feature_values = []
        # Mapeo para convertir las etiquetas a valores numéricos para feature_6
        flavanoids_map = {
            "Bajo (<1.0)": 0.5,
            "Medio (1.0-2.5)": 1.75,
            "Alto (>2.5)": 3.0
        }
        for i in range(13):
            value = input[f"feature_{i}"]()
            # Caso especial para feature_6 (flavanoids)
            if i == 6 and value in flavanoids_map:
                feature_values.append(flavanoids_map[value])
                continue
        
            try:
                # Intentamos convertir explícitamente a float CADA valor.
                # Esto manejará números de sliders y strings de select/radio.
                feature_values.append(float(value))
            except (ValueError, TypeError):
                print(f"Advertencia: No se pudo convertir el valor '{value}' de la característica {i} a float. Usando NaN.")
                feature_values.append(np.nan)

        final_array = np.array([feature_values])
        if np.isnan(final_array).any():
             print("Error: Hay valores no numéricos o faltantes en la entrada.")
             # Podríamos devolver None aquí si quisiéramos detener el proceso antes
             # return None
             pass
        return final_array

    @reactive.Calc
    def get_scaled_features():
        """ Escala las características introducidas por el usuario. """
        features = get_input_features()
        if features is None or np.isnan(features).any():
             print("Skipping scaling due to invalid input features.")
             return None
        try: # Convertir el array a DataFrame con los nombres de las características
            features_df = pd.DataFrame(features, columns=caracteristicas)
            scaled_features = scaler.transform(features_df)
            return scaled_features
        except ValueError as e:
            print(f"Error durante el escalado: {e}. Comprueba las entradas.")
            return None
        except Exception as e:
            print(f"Error inesperado durante el escalado: {e}")
            return None

    @reactive.Calc
    def selected_model():
        """ Devuelve el objeto del modelo sklearn seleccionado. """
        return models[input.model_select()]

    @output
    @render.text
    def prediction_output():
        """ Realiza la predicción y devuelve el nombre de la variedad. """
        model = selected_model()
        scaled_features = get_scaled_features()
        if scaled_features is None:
            return "Error: Datos de entrada inválidos o incompletos. No se puede realizar la predicción."
        # Opcional: Doble chequeo por si el scaler no dio error pero aún hay NaNs
        if np.isnan(scaled_features).any():
             return "Error: Valores inválidos detectados después del escalado."
        try:
            prediction_idx = model.predict(scaled_features)[0]
            predicted_variety = wine_variedades[prediction_idx]
            return f"La variedad predicha es: {predicted_variety}"
        except Exception as e:
            print(f"Error durante la predicción: {e}")
            return f"Error durante la predicción. Verifica las entradas."

    # --- Lógica Reactiva para las Métricas ---
    @reactive.Calc
    def model_predictions_on_test():
        model = selected_model()
        return model.predict(X_test_scaled)

    @output
    @render.text
    def accuracy_output():
        model = selected_model()
        y_pred = model_predictions_on_test()
        acc = accuracy_score(y_test, y_pred)
        model_name = "Decision Tree" if input.model_select() == "dt" else "Random Forest"
        return f"Precisión del modelo {model_name} en el test set: {acc:.4f}"

    @output
    @render.text
    def class_report_output():
        y_pred = model_predictions_on_test()
        report = classification_report(y_test, y_pred, target_names=wine_variedades)
        return report

    @output
    @render.plot(alt="Matriz de Confusión")
    def confusion_matrix_plot():
        y_pred = model_predictions_on_test()
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=wine_variedades, yticklabels=wine_variedades, ax=ax)
        ax.set_xlabel('Predicción')
        ax.set_ylabel('Valor Real')
        ax.set_title('Matriz de Confusión')
        return fig

    @output
    @render.plot(alt="Importancia de Características")
    def feature_importance_plot():
        model = selected_model()
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(range(len(importances)), importances[indices], align='center')
            ax.set_xticks(range(len(importances)))
            ax.set_xticklabels(np.array(caracteristicas)[indices], rotation=90)
            ax.set_xlim([-1, len(importances)])
            ax.set_xlabel('Característica')
            ax.set_ylabel('Importancia')
            ax.set_title('Importancia de las Características')
            plt.tight_layout()
            return fig
        else:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'Importancia de características no disponible.',
                    horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            return fig

# --- Crear la aplicación Shiny ---
app = App(app_ui, server)
# Nota: Ejecuta con 'shiny run app.py --reload'
