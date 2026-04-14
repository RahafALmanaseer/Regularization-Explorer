Regularization Explorer Project
This is my project for the Module 5 stretch assignment. The goal was to see how regularization affects model coefficients.

I used a dataset about telecom churn and trained a bunch of LogisticRegression models. I looped through 20 different C values (from 0.001 to 100) to change the regularization strength. I did this for both L1 (Lasso) and L2 (Ridge) penalties.

For each model, I saved the coefficients and then used matplotlib to plot them on a graph. This graph is called a regularization path.

Files
regularization_explorer.py: The Python script I wrote. It does all the work.
data/telecom_churn.csv: The data I used.
regularization_path_plot.png: The final plot that the script makes.
README.md: This file.

This plot was really helpful to understand the difference between L1 and L2.

With L1 (Lasso) on the left, you can see that as C gets smaller (stronger regularization), many lines drop straight to zero. This means L1 is good at getting rid of features it doesn't think are important. Features like tenure and contract_type seem to be the most important since their lines stay above zero the longest.

With L2 (Ridge) on the right, the lines all get smaller and move toward zero, but they don't actually hit zero. L2 just shrinks the coefficients to make the model less complex, but it keeps all the features.

My thoughts: If I wanted to simplify my model and only keep the most important features, I would definitely use L1. If I wanted to keep all my features but just reduce their impact to prevent overfitting, I'd use L2.
