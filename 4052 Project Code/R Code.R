
# ============================================

library(dplyr)

set.seed(1234)

dat = read.csv(
  "C:\\Users\\tejir\\Downloads\\listings (1).csv\\listings.csv",
  stringsAsFactors = FALSE
)
#column check
dim(dat)

#Data cleaning
keep = c(
  "price",
  "accommodates",
  "bathrooms",
  "bedrooms",
  "beds",
  "room_type",
  "availability_365",
  "number_of_reviews",
  "review_scores_rating",
  "host_is_superhost",
  "instant_bookable",
  "minimum_nights"
)

dat = dat %>%
  select(all_of(keep))

str(dat)

dat = dat %>%
  mutate(price = as.numeric(gsub("[$,]", "", price))) %>%
  filter(!is.na(price), price > 0) %>%
  mutate(log_price = log(price))

summary(dat$price)
summary(dat$log_price)

colSums(is.na(dat))

dat = dat %>%
  filter(complete.cases(.))

dim(dat)

dat = dat %>%
  mutate(
    room_type = as.factor(room_type),
    host_is_superhost = as.factor(host_is_superhost),
    instant_bookable = as.factor(instant_bookable)
  )

str(dat)

n = nrow(dat)
train = sample(n, 0.8 * n)

airbnb_train = dat[train, ]
airbnb_test = dat[-train, ]

dim(airbnb_train)
dim(airbnb_test)

lm.fit = lm(
  log_price ~ accommodates + bathrooms + bedrooms + beds +
    room_type + availability_365 + number_of_reviews +
    review_scores_rating + host_is_superhost +
    instant_bookable + minimum_nights,
  data = airbnb_train
)

summary(lm.fit)

par(mfrow = c(1, 3))
plot(lm.fit, which = c(1, 2, 5))

lm.pred.log = predict(lm.fit, airbnb_test)
lm.pred.price = exp(lm.pred.log)

rmse = sqrt(mean((airbnb_test$price - lm.pred.price)^2))
mae = mean(abs(airbnb_test$price - lm.pred.price))

rmse
mae

plot(
  airbnb_test$price,
  lm.pred.price,
  xlab = "Observed Price",
  ylab = "Predicted Price",
  main = paste0("Linear Regression: Observed vs Predicted\nRMSE = ", round(rmse, 2)),
  pch = 16,
  col = rgb(0, 0, 1, alpha = 0.5)
)

abline(0, 1, lty = 2, col = "red", lwd = 2)
lines(lowess(lm.pred.price ~ airbnb_test$price), col = "darkgreen", lwd = 2)

legend(
  "bottomright",
  legend = c("Perfect prediction", "Lowess smooth"),
  lty = c(2, 1),
  col = c("red", "darkgreen"),
  lwd = 2,
  cex = 0.6
)

# ============================================
## Random forest
library(ranger)
set.seed(1234)

# Train the random forest model
rf.fit = ranger(
  log_price ~ accommodates + bathrooms + bedrooms + beds +
    room_type + availability_365 + number_of_reviews +
    review_scores_rating + host_is_superhost +
    instant_bookable + minimum_nights,
  data = airbnb_train,
  num.trees = 500, 
  mtry = floor(sqrt(11)),
  importance = "impurity",
  respect.unordered.factors = "order"  
)

# View basic model information
print(rf.fit)

# Variable Importance Plot
importance_df = data.frame(
  Variable = names(rf.fit$variable.importance),
  Importance = rf.fit$variable.importance
)
importance_df = importance_df[order(-importance_df$Importance), ]

# Draw the bar chart
library(ggplot2)
ggplot(importance_df, aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Random Forest Variable Importance",
       x = "Variable", y = "Importance (Increase in Node Purity)") +
  theme_minimal()

# Predict on the test set
# Predict log_price
rf.pred.log = predict(rf.fit, airbnb_test)$predictions

# Convert back to the original price scale
rf.pred.price = exp(rf.pred.log)

# Calculate the RMSE and MAE on the test set
rf.rmse = sqrt(mean((airbnb_test$price - rf.pred.price)^2))
rf.mae = mean(abs(airbnb_test$price - rf.pred.price))

cat("Random Forest Test Set Performance:\n")
cat(paste0("RMSE: ", round(rf.rmse, 2), "\n"))
cat(paste0("MAE:  ", round(rf.mae, 2), "\n"))

# Predicted Effect Diagram: Observed Values vs Predicted Values
par(mfrow = c(1, 1))

# Draw the scatter plot
plot(
  airbnb_test$price,
  rf.pred.price,
  xlab = "Observed Price",
  ylab = "Predicted Price",
  main = paste0("Random Forest: Observed vs Predicted\nRMSE = ", round(rf.rmse, 2)),
  pch = 16,
  col = rgb(0, 0, 1, alpha = 0.5)
)

# Add diagonal, perfect prediction line
abline(0, 1, lty = 2, col = "red", lwd = 2)

# Add the low-smoothness curve to observe the deviation trend
lines(lowess(rf.pred.price ~ airbnb_test$price), col = "darkgreen", lwd = 2)

# Add legend
legend("bottomright", 
       legend = c("Perfect prediction", "Lowess smooth"),
       lty = c(2, 1), 
       col = c("red", "darkgreen"),
       lwd = 2,
       cex = 0.6) 

# ============================================
# Ridge regression
library(glmnet)
set.seed(1234)

# Create model matrices
x.train = model.matrix(
  log_price ~ accommodates + bathrooms + bedrooms + beds +
    room_type + availability_365 + number_of_reviews +
    review_scores_rating + host_is_superhost +
    instant_bookable + minimum_nights,
  data = airbnb_train
)[, -1]

y.train = airbnb_train$log_price

x.test = model.matrix(
  log_price ~ accommodates + bathrooms + bedrooms + beds +
    room_type + availability_365 + number_of_reviews +
    review_scores_rating + host_is_superhost +
    instant_bookable + minimum_nights,
  data = airbnb_test
)[, -1]

y.test = airbnb_test$log_price

# Cross-validated ridge regression
cv.ridge = cv.glmnet(
  x.train,
  y.train,
  alpha = 0
)

# Best lambda
best.lambda = cv.ridge$lambda.min
best.lambda

# Fit ridge model using best lambda
ridge.fit = glmnet(
  x.train,
  y.train,
  alpha = 0,
  lambda = best.lambda
)

# View model information
print(ridge.fit)

# Cross-validation plot
plot(cv.ridge)

# Predict on the test set
ridge.pred.log = predict(ridge.fit, s = best.lambda, newx = x.test)
ridge.pred.price = exp(ridge.pred.log)

# Calculate RMSE and MAE on the test set
ridge.rmse = sqrt(mean((airbnb_test$price - ridge.pred.price)^2))
ridge.mae = mean(abs(airbnb_test$price - ridge.pred.price))

cat("Ridge Regression Test Set Performance:\n")
cat(paste0("RMSE: ", round(ridge.rmse, 2), "\n"))
cat(paste0("MAE:  ", round(ridge.mae, 2), "\n"))

# Observed vs predicted plot
par(mfrow = c(1, 1))

plot(
  airbnb_test$price,
  ridge.pred.price,
  xlab = "Observed Price",
  ylab = "Predicted Price",
  main = paste0("Ridge Regression: Observed vs Predicted\nRMSE = ", round(ridge.rmse, 2)),
  pch = 16,
  col = rgb(0, 0, 1, alpha = 0.5)
)

abline(0, 1, lty = 2, col = "red", lwd = 2)

lines(lowess(ridge.pred.price ~ airbnb_test$price), col = "darkgreen", lwd = 2)

legend(
  "bottomright",
  legend = c("Perfect prediction", "Lowess smooth"),
  lty = c(2, 1),
  col = c("red", "darkgreen"),
  lwd = 2,
  cex = 0.6
)

results = data.frame(
  Method = c("Linear Regression", "Random Forest", "Ridge Regression"),
  RMSE = c(rmse, rf.rmse, ridge.rmse),
  MAE = c(mae, rf.mae, ridge.mae)
)

results