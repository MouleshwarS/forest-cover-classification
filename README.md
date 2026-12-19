# Forest Cover Classification

Designed ML and Deep Learning models with optimal hyperparameters to predict the forest cover type in the Roosevelt National Forest using cartographic, hydrological, solar irradiance, and soil features, and built an interactive Gradio app for real-time inference.

## Repository Structure

<details>
<summary><b>Click to expand the repository structure</b></summary>

<br>

- **`notebooks/`**
  - `ForestCover_EDA.ipynb` — Exploratory data analysis and feature distribution study of the forest cover dataset.
  - Benchmarking notebooks (`LR`, `DT`, `RF`, `HGB`, `NN`, `Residual_MLP`) for 7-class forest cover classification.
- **`forest-cover-app/`** — Interactive Gradio web application (`app.py`), shared domain feature engineering (`features.py`), trained Tabular Residual MLP weights (`.pth`), fitted `ColumnTransformer` preprocessing pipeline (`.joblib`), and sample survey data (`sample_forest_survey.csv`).

</details>

## Dataset Description

The dataset contains cartographic, hydrological, solar irradiance, and USFS soil survey observations from `4` wilderness areas of the Roosevelt National Forest in northern Colorado across `7` forest cover classes (*Spruce/Fir*, *Lodgepole Pine*, *Ponderosa Pine*, *Cottonwood/Willow*, *Aspen*, *Douglas-fir*, and *Krummholz*).

[Forest Cover Type Dataset (Kaggle)](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset)

<table>
  <thead>
    <tr>
      <th align="center" colspan="2">Generic Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Number of samples</td>
      <td align="center"><code>581,012</code></td>
    </tr>
    <tr>
      <td align="center">Number of attributes</td>
      <td align="center"><code>55</code></td>
    </tr>
    <tr>
      <td align="center">Input features</td>
      <td align="center"><code>54</code> raw / <code>63</code> engineered (continuous terrain metrics + binary soil/wilderness indicators)</td>
    </tr>
    <tr>
      <td align="center">Target variable</td>
      <td align="center"><code>Cover_Type</code> (<code>1</code> to <code>7</code>)</td>
    </tr>
  </tbody>
</table>

During preprocessing, domain-specific physical terrain features (`Euclidean_Dist_To_Hydrology`, `Elevation_Hydrology_Diff`, `Hillshade_Mean`, `Hillshade_Range`, `Aspect_Sin`, `Aspect_Cos`, `Mean_Landmark_Dist`, `Hydro_Road_Sum`, and `Hydro_Fire_Sum`) were engineered, and class labels were zero-indexed (`0` to `6`) for PyTorch training. The dataset was partitioned into **64% training**, **16% validation**, and **20% test** subsets, and continuous input features were standardized via `StandardScaler` (inside a leak-free `ColumnTransformer`) fitted exclusively on the training set.

## Models Evaluated

For all tuned classical ML models, optimal hyperparameters were selected by evaluating candidate configurations (`ParameterGrid`) directly on the validation subset. Detailed metrics (**Accuracy**, **Precision**, **Recall**, and **F1-Score**) along with confusion matrices are documented inside each model's notebook.

- **Logistic Regression**
- **Decision Tree Classifier**
- **Random Forest Classifier**
- **Histogram-Based Gradient Boosting Classifier**
- **PyTorch Neural Network** *(feedforward architecture trained via mini-batch gradient descent)*
- **Tabular Residual MLP** *(deep residual network with skip connections, BatchNorm, and SiLU activations, trained with AdamW and cosine annealing to power the Gradio simulator)*
