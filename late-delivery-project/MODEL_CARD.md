# Model card
- **Model:** logistic regression, class weights balanced, C tuned by randomised search.
- **Use:** flag a shipment at dispatch so staff can check or reroute it. Not for judging drivers or staff.
- **Data:** synthetic, 250,000 shipments, about 20% late, 1.5 million rows across four tables.
- **Test results (latest 15% by time):** PR-AUC 0.69, ROC-AUC 0.84, recall 0.78, precision 0.47.
- **Threshold:** 0.49, chosen on validation with assumed costs of Rs 100 per flag and Rs 500 per missed delay.
- **Limits:** results say nothing about real-world accuracy. No weather, driver or live traffic data. Balanced class weights mean the score is not a calibrated probability. Retrain and re-agree costs before real use.
