# Movie_Success_Prediction

Predict box-office revenue (regression) from movie metadata (budget, genres, cast, director, release date, etc.)

## Structure
- `data/` - raw, processed, external
- `notebooks/` - exploratory notebooks
- `src/` - modular code (preprocessing, feature engineering, training, evaluation)
- `models/` - saved model artifacts
- `app/` - Streamlit & Flask demo apps
- `reports/` - figures and final report

## Quickstart
1. Create virtual environment: `python -m venv venv && source venv/bin/activate`  
2. Install dependencies: `pip install -r requirements.txt`  
3. Place raw dataset into `data/raw/` (e.g., `tmdb_movies.csv`)  
4. Run preprocessing & training:
   ```bash
   python -m src.train_model --data-path data/raw/tmdb_movies.csv --output models/best_model.pkl

Launch Streamlit UI:

streamlit run app/streamlit_app.py