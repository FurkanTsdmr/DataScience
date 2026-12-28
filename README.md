# DataScience

My data science notebooks, in the order I learned: Python basics, data analysis, statistics, then machine learning. There are 126 of them. Most explanations are in Turkish.

## Start here

| Project | What it does | Test result |
|:--|:--|:--|
| [Star, galaxy or quasar?](ML/21-XGBoost.ipynb) | Classifies 10,000 objects from the Sloan Digital Sky Survey with XGBoost | 98.8% accuracy |
| [How busy is the gym?](ML/15-CrowdednessattheCampusGym.ipynb) | Predicts the number of people in a campus gym, comparing linear, KNN, tree and random forest models | R² 0.92 (random forest) |
| [Forest fires in Algeria](ML/4-AlgerianForestFires.ipynb) | Predicts the Fire Weather Index with linear, Lasso, Ridge and ElasticNet regression | R² 0.98 (linear) |
| [Income over 50K](ML/14-RandomForestClassifier.ipynb) | Predicts income level from census data with a tuned random forest | 86% accuracy |
| [Customer churn, end to end](ML/customerss/customer-churn-prediction) | Goes from raw data to cleaning, statistics, modelling, tests and an API, on synthetic data | ROC-AUC 0.715 |
| [Olist e-commerce analysis](DataScience/proje/proje.ipynb) | Joins seven tables of Brazilian orders, payments and reviews to study payment behaviour | Analysis only |

Scores come from the saved notebook outputs. For churn, only 8.2% of customers leave, so ROC-AUC says more than accuracy.

## Machine learning

| Topic | Notebooks |
|:--|:--|
| Linear and polynomial regression | [simple](ML/1-SimpleLinearRegression.ipynb.ipynb), [multiple](ML/2-multiplegradesdataset.ipynb), [polynomial](ML/3-PolynomialRegression.ipynb.ipynb) |
| Regularisation and scaling | [Lasso, Ridge, ElasticNet](ML/4-AlgerianForestFires.ipynb), [scaler differences](ML/5.1-ScalerDifferences.ipynb), [model comparison with LazyPredict](ML/5-RegressionDecision.ipynb) |
| Logistic regression | [introduction](ML/6-LogisticRegressionIntro.ipynb), [multiclass](ML/7-LogisticRegressionMultiClass.ipynb), [fraud detection and ROC](ML/8-LogisticRegressionAdvaced.ipynb) |
| Support vector machines | [classification](ML/9-SVMClassifier.ipynb), [diamond prices](ML/10-Diamonds.ipynb) |
| K-nearest neighbours | [iris](ML/11-Iris.ipynb), [health risk](ML/12-KNNClassifierAndRegressor.ipynb), [house energy](ML/12.1HouseEnergy.ipynb) |
| Trees and random forests | [decision tree](ML/13-DecisionTreeClassifier.ipynb.ipynb), [random forest](ML/14-RandomForestClassifier.ipynb) |
| Boosting | [AdaBoost: diabetes](ML/16-%20Diabetes.ipynb), [AdaBoost: car prices](ML/17-CarDekhoAdaboostRegressor.ipynb), [gradient boosting: concrete](ML/18-GradientBoostingRegressor.ipynb), [gradient boosting: heart disease](ML/19-heart.ipynb), [XGBoost](ML/21-XGBoost.ipynb), [LightGBM](ML/24-LightGBM.ipynb) |
| Comparing models | [housing prices](ML/22-HousingPrice.ipynb), [Data Science Hand Book](ML/DataScienceHandProject/dataScienceHandBook.ipynb) |

Shorter exercises are in [BasicExampleML](ML/BasicExampleML). The Home Credit notebooks are in [homecredits](homecredits/home-credit-default-risk).

## Data analysis

| Topic | Notebooks |
|:--|:--|
| NumPy | [introduction](DataScience/1-IntroToNumpy.ipynb), [matrices](DataScience/2-NumpyMatrices.ipynb), [operations](DataScience/3-NumpyOperations.ipynb) |
| pandas | [Series](DataScience/4-Pandas.ipynb), [DataFrames](DataScience/5-IntroToDataFrame.ipynb), [Excel and CSV](DataScience/6-DataFrameExcelCsvRead.ipynb), [concat and merge](DataScience/7-DataFramesConcatMerge.ipynb), [apply](DataScience/8-DataFramesApply.ipynb) |
| Visualisation | [Matplotlib](DataScience/9%20-%20IntroToMatplotib.ipynb), [Matplotlib styles](DataScience/10-MatplotlibStyles.ipynb), [seaborn](DataScience/kaggle/11-Seaborn.ipynb), [box plots](DataScience/kaggle/12-Boxplot.ipynb) |
| Preparing features | [feature engineering](DataScience/14-IntroToFeatureEngineering.ipynb), [balancing with SMOTE](DataScience/15%20-%20BalancingData.ipynb), [encoding](DataScience/16-EncodingData.ipynb) |
| Statistics | [statistics and probability](UdemyEgitim/DataScience/1-%C4%B0statistikveOlas%C4%B1l%C4%B1k.ipynb), [hypothesis tests](UdemyEgitim/DataScience/Hipotezp-degeri.ipynb) |
| Kaggle datasets | [Google Play apps](DataScience/kaggle/Google%20Play%20Store%20Apps/17-GooglePlay.ipynb), [Olympic athletes](DataScience/kaggle/Athlete_Events.ipynb), [wine quality](DataScience/kaggle/wineQuality.ipynb) |

## Python basics

The numbered notebooks in the main folder, from [variables](1-Variable.ipynb) and [loops](10-Loops.ipynb) to [functions](14-Functions.ipynb), [classes](16-ClassesOOP.ipynb) and [error handling](19-HandlingErrors.ipynb).

## Run it yourself

```bash
git clone https://github.com/FurkanTsdmr/DataScience.git
cd DataScience
pip install jupyter numpy pandas matplotlib seaborn scikit-learn scipy statsmodels plotly xgboost lightgbm imbalanced-learn lazypredict
jupyter lab
```

Open each notebook from its own folder, because the data files are loaded by relative path.

---

By [Furkan Taşdemir](https://github.com/FurkanTsdmr). I also teach these topics in Turkish on [Kod Mimarı](https://www.youtube.com/@KodMimar).
