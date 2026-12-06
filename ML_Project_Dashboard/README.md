# Bot detection: dashboard, bot checker and slides

- `index.html` is the dashboard, the place for results. Its tabs are Summary, Data, Logistic regression (switch between the 21 profile features and "+ tweet PCA score"), PCA + KNN and K-means.
- `app.html` is the bot checker. Enter an account's profile, and optionally paste its tweets, and the group's models score it. It runs entirely in the browser and sends nothing anywhere.
- `twitter-bot-detection.pptx` is the 10-slide presentation, the place for the how: the story, the methods and the notebook graphs, with speaker notes and links to each dashboard tab. Slide 3 embeds a 24-second clip, "Will Smith Eating Spaghetti - 2023 vs 2026" (Newsgab, youtube.com/watch?v=IjaBUk3D5Uw). `twitter-bot-detection.pdf` is the same deck as a PDF for Canvas (the clip shows as a still with its link).
- `AI-REPORT.md` describes how generative AI was used, which code is AI-generated, and how it was tested.

The pages reproduce the group's code: `kmeans.ipynb`, Savannah's logistic regression notebook (Dec 5 version: cost = false positives + false negatives, threshold 0.46), and the KNN-Tweets `src/` code (tweet descriptors and the tweet PCA score). Models are fit on the TwiBot-20 training split. Test-set results appear only where a branch notebook scores the test set (logistic regression and k-means). The pages hold only numbers and model parameters: no IDs, handles or tweet text.

**AI-generated code:** `index.html` and `app.html` were generated with Claude Code (Anthropic) and checked against the notebooks and Python, as described in `AI-REPORT.md`.

Dashboard links in the slides point to `https://jakemacgrad.github.io/ML_Final_Project/`. They work once GitHub Pages is turned on for `main` → `/docs` (Settings → Pages).
