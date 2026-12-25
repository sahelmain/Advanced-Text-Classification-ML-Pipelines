# Classical text classification pipelines

[Main project and evaluation](https://github.com/sahelmain/AI-Human-Text-Detection-Deep-Learning)

The [experiment notebook](advanced_text_classification_ml_pipelines.ipynb) extends the [first assignment](https://github.com/sahelmain/Text-Classification-Human-vs-AI-) with scikit-learn pipelines, cross-validation, feature selection, voting and stacking. It classifies labelled English essays as human-written or AI-generated.

## Reading the saved outputs

| Comparison in the notebook | Historical accuracy |
| --- | ---: |
| SVM in the SVM and decision tree metrics table | 96.38% |
| Decision tree in the same table | 84.99% |
| Sigmoid SVM in the separate kernel-selection section | 96.25% |

These experiments use different configurations. Several comparisons reuse evaluation data, so the scores are exploratory. The [869 prediction rows](data/predictions/Sahel_Azzam_assignment2_predictions.csv) correspond to a separate unlabelled input and cannot establish accuracy. The main project covers how the revised neural experiment isolates the test rows.

## Run the notebook

Use Jupyter with pandas, NumPy, scikit-learn, NLTK, matplotlib, seaborn, SciPy and joblib. Supply `AI_vs_human_train_dataset.csv` with `essay` and `label` columns and `Final_test_data.csv` for the prediction section. Neither input is distributed here. Run in a copy to preserve the saved outputs. The notebook may download NLTK data and write model files and predictions.

[Classical Streamlit app](https://github.com/sahelmain/AI-Human-Text-Detection-App)
