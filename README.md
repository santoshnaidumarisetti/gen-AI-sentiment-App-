# GenAI Media Sentiment: Streamlit app

Front end for the notebook *Predicting Societal Sentiments Towards Generative AI*.

## Folder layout
```
santhosh 1/
├── app.py
├── requirements.txt
├── .streamlit/config.toml
└── outputs/                  <- created by the notebook's last two cells
    ├── genai_sentiment_results.csv
    ├── weekly_sentiment_index.csv
    ├── six_month_sentiment_forecast.csv
    ├── bertopic_topic_analysis.csv
    ├── structural_breakpoints.csv
    ├── roberta_sentiment_model/
    ├── bertopic_model/
    └── prophet_model.json
```

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
If `outputs` is somewhere else, paste its path into the sidebar (or set `GENAI_OUTPUT_DIR`).

## Tabs
- **Try the model**: type or paste an article, get RoBERTa probabilities and the closest BERTopic theme; score a whole CSV.
- **Overview**: sentiment mix, volume by month, sources.
- **Trend & breakpoints**: weekly index, 4-week median, PELT regimes.
- **Topics**: themes, sentiment by theme, drill-down.
- **Forecast**: Prophet 6-month outlook with 95% interval.
- **Articles**: filter and download the scored articles.

## Notes
- Without `roberta_sentiment_model/`, the app downloads the model from Hugging Face (needs internet).
- `bertopic_model/` is optional; without it the theme prediction is skipped.
- The sidebar has a *synthetic demo data* switch to preview the layout. Those numbers are fake.
"# gen-AI-sentiment-App-" 
"# gen-AI-sentiment-App-" 
