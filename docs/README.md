# Bot detection: dashboard, bot checker and slides

- `index.html` is the dashboard: Summary, Data, Logistic regression, PCA + KNN and K-means tabs.
- `twitter-bot-detection.pptx` is the 10-minute final presentation, with speaker notes.
- `app.html` is the bot checker. Enter an account's profile, and optionally paste its tweets, and the group's three models score it. It runs entirely in the browser and sends nothing anywhere.

Both pages reproduce the group branches: `Logistic_Regression` (2552c00), `KNN-Tweets` (eea22d3) and `k-means` (420dd16). They use the TwiBot-20 training split only and hold numbers and model parameters only: no IDs, handles or tweet text.

To view them, turn on GitHub Pages for this branch's `/docs` folder (Settings → Pages), or download both files into one folder and open `index.html`.
