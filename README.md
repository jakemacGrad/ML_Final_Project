# ML_Final_Project  
Machine Learning I final project DS 6030  
# ML Final Project -  Predicting If a Twitter Account is a Human or Bot


## Authors

- [@Sree Srinivasan](https://github.com/sree-srinivasan)
- [@Savannah Fox](https://github.com/SavannahFox)
- [@Keshav Bhakta](https://github.com/keshavb0824)
- [@Paola Quiroga](https://github.com/paoqui23)
- [@Jake MacMillan](https://github.com/jakemacgrad)


# Problem Selection & Project Summary
Can we tell if a twitter account is a bot or human?

***How to receive datasets:*** Request access and download dataset from https://drive.google.com/drive/folders/1hP4F4gUxRh5YPLaA2YqVTCJWFyfyRju8?usp=drive_link
Unfortunately we cannot public publish the data in this repo even though it says to in the rubric. Once you have access to the data, download train.json and test.json. Clean the datasets using conversion.ipynb. conversion.ipynb will output train_users_cleaned.csv, test_users_cleaned.csv, train_tweets.csv, and test_tweets.csv. burner_user.csv is also included in the google drive folder but is not needed to create the models. Once you have all the cleaned datasets, you will be able to run all of our code.


Originally we found and downloaded the Twibot-20 dataset from https://botometer.osome.iu.edu/bot-repository/datasets.html


***Variables after Data Cleaning***
- created_at
- user.id	user.name
- user.screen_name
- user.location
- user.description
- user.url	
- user.followers_count
- user.friends_count
- user.listed_count	
- user.created_at
- user.favourites_count	
- user.geo_enabled 
- user.verified	
- user.statuses_count
- user.is_translation_enabled
- user.profile_background_color	
- user.profile_background_image_url	
- user.profile_background_tile	
- user.profile_image_url
- user.profile_banner_url
- user.profile_link_color	
- user.profile_sidebar_border_color	
- user.profile_sidebar_fill_color
- user.profile_text_color
- user.profile_use_background_image	
- user.has_extended_profile
- user.default_profile
- user.translator_type	
- user.is_human



## Acknowledgements
Twibot-20 Dataset collected and provided by Shangbin Feng and team - shangbin@cs.washington.edu
 - [TwiBot-20: A Comprehensive Twitter Bot Detection Benchmark](https://arxiv.org/pdf/2106.13088)
 - [Additional Information about Twibot Dataset](https://botometer.osome.iu.edu/bot-repository/datasets.html)

 ## AI Disclosure
PCA-KNN-REPORT.md is the full write-up of each version tried and the results. Here are the files AI helped created:

- Tweet_patterns.py which read each account’s tweets (english ones) and then turned them into 14 habits such as hashtags, retweets, etc.
- Tweet_pca.py then scaled those 14 numbers by running a PCA and used cross-validation to pick a singular component as the tweet PCA score
- Tweet_pca_knn.py is a separate model which runs the PCA on 14 numbers (8 components) and then scores each account using its 35 nearest neighbours. 
- Evaluate_tweet_scores.py. The PCA + KNN model tests how well tweets alone can catch bots without the profile or checkmark, and it reached about 0.70 AUC in cross-validation, compared with 0.63 for the single tweet score

Tests that claude helped me with to make sure code is good: 
- Test_tweet_style.py checks that the tweet measurements are counted correctly
- test_tweet_pca.py checks that the PCA score is built correctly and never uses test labels
- Test_tweet_pca_knn.py checks that the KNN model saves, reloads and flags accounts correctly
- Test_evaluate_tweet_scores.py checks that the comparison math is right


