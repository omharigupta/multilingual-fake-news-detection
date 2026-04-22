# Engineering Rules

## Model Rules
- Use only pretrained models
- Prefer multilingual models
- Cache embeddings

## API Rules
- Max response time: 3 seconds
- Max articles: 5
- Use async calls

## Data Rules
- Filter trusted sources only
- Log all predictions
- Maintain config-driven system

## Performance Rules
- Load models at startup
- Avoid repeated model loading
- Use batching where possible

## Security Rules
- Validate user input
- Add API rate limiting
- Prevent scraping abuse