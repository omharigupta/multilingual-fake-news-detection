# Setup Instructions

## 1. Install dependencies
pip install -r requirements.txt

## 2. Run API Server
python api/api.py

## 3. Run Dashboard (Optional)
streamlit run dashboard/app.py

## 4. Test API
curl -X POST http://localhost:8000/predict \
-d '{"text":"India won the match"}'

## Notes
- Internet required for news APIs
- Models will auto-download on first run
- Keep max articles = 5 for performance