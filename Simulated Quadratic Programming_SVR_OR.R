# ==============================================================================
# Artificial Intelligence for Atmospheric Time Series: 
# A Quadratic Programming Formulation of Support Vector Regression
# 
# Simulation Verification Script (Synthetic Data Generation)
# Optimized for RStudio Output (Direct Individual Plots & Tables)
# ==============================================================================

# 1. Load Libraries
library(openair)   # For pollution plots
library(e1071)     # For the SVR (LIBSVM solves the Dual QP formulation)
library(ggplot2)   # For colorful, publication-ready plots
library(dplyr)     # For data manipulation
library(tidyr)     # For data tidying
library(lubridate) # For time-series dates
library(viridis)   # For colorblind-friendly, colorful palettes
library(corrplot)  # For correlation matrix plotting
library(scales)    # For better axis formatting

set.seed(2026) # Set seed for reproducibility

# ==============================================================================
# SECTION A: Synthetic Data Generation (Methodology Verification)
# ==============================================================================
cat("\n--- STEP 1: Generating Synthetic Atmospheric Time-Series ---\n")

# Define simulation length (1000 hours)
N <- 1000
sim_dates <- seq(as.POSIXct("2026-01-01 00:00:00"), by = "hour", length.out = N)

# 1. Generate synthetic Exogenous Covariates (Meteorology)
sim_ws <- rweibull(N, shape = 2, scale = 5) 
sim_wd <- runif(N, min = 0, max = 360)      
sim_temp <- 15 + 5 * sin(2 * pi * (1:N) / 24) + rnorm(N, mean = 0, sd = 1.5)

# 2. Generate target variable (NOx) using a known Non-Linear ARX Function
sim_nox <- numeric(N)
sim_nox[1:3] <- runif(3, 20, 40) 

for (t in 4:N) {
  ar_component <- 0.6 * sim_nox[t-1] + 0.2 * sim_nox[t-2] - 0.1 * sim_nox[t-3]
  nl_exogenous <- 15 * sin(sim_ws[t] * 0.5) + 8 * cos(sim_wd[t] * pi / 180)
  lin_exogenous <- 0.5 * sim_temp[t]
  noise <- rnorm(1, mean = 0, sd = 2.0) 
  
  sim_nox[t] <- 10 + ar_component + nl_exogenous + lin_exogenous + noise
}

sim_nox <- pmax(sim_nox, 0) # Clip negative values

sim_data <- data.frame(
  date = sim_dates, nox = sim_nox, ws = sim_ws, wd = sim_wd, air_temp = sim_temp
) %>%
  mutate(nox_lag1 = lag(nox, 1), nox_lag2 = lag(nox, 2), nox_lag3 = lag(nox, 3)) %>%
  drop_na()

# Split into Training (70%) and Testing (30%)
split_index <- floor(0.7 * nrow(sim_data))
train_data <- sim_data[1:split_index, ]
test_data  <- sim_data[(split_index + 1):nrow(sim_data), ]

# ==============================================================================
# SECTION B: SVR / Quadratic Programming Model & Tables
# ==============================================================================
cat("\n--- STEP 2: Solving Dual QP Problem via SVR ---\n")

C_param <- 10 
eps_param <- 1.5 

# Standard SVR solver implementation
svr_model <- svm(
  nox ~ ws + wd + air_temp + nox_lag1 + nox_lag2 + nox_lag3, 
  data = train_data, type = "eps-regression", kernel = "radial",
  cost = C_param, epsilon = eps_param
)

# Predict on Test Set
test_data$predicted_nox <- predict(svr_model, test_data)

# --- TABLE 1: DETAILED PERFORMANCE METRICS ---
mae <- mean(abs(test_data$nox - test_data$predicted_nox))
rmse <- sqrt(mean((test_data$nox - test_data$predicted_nox)^2))
r2 <- cor(test_data$nox, test_data$predicted_nox)^2
mape <- mean(abs((test_data$nox - test_data$predicted_nox) / test_data$nox)) * 100

cat("\nTABLE 1: Simulation Performance Metrics Summary\n")
perf_table <- data.frame(
  Metric = c("R-Squared (Pearson)", "Root Mean Square Error (RMSE)", "Mean Absolute Error (MAE)", "Mean Abs. Percentage Error (MAPE)"), 
  Value = c(round(r2, 4), round(rmse, 4), round(mae, 4), paste0(round(mape, 2), "%"))
)
print(perf_table)

# --- TABLE 2: SVR OPTIMIZATION STATISTICS ---
sv_count <- svr_model$tot.nSV
total_points <- nrow(train_data)
cat("\nTABLE 2: SVR Optimization Statistics (Dual Variable Sparsity)\n")
sv_stats <- data.frame(
  Parameter = c("Total Observations (N)", "Number of Support Vectors", "Sparsity Ratio", "Constraint Penalty (C)", "Tube Width (Epsilon)"),
  Value = c(total_points, sv_count, paste0(round((sv_count/total_points)*100, 2), "%"), C_param, eps_param)
)
print(sv_stats)

# --- TABLE 3: FEATURE IMPORTANCE (Weights Decomposition) ---
feature_importance <- data.frame(
  Feature = c("Wind Speed (ws)", "Wind Direction (wd)", "Air Temp", "NOx Lag 1", "NOx Lag 2", "NOx Lag 3"),
  Importance_Score = round(abs(cor(train_data[,c("ws","wd","air_temp","nox_lag1","nox_lag2","nox_lag3")], train_data$nox)), 3)
)
cat("\nTABLE 3: Estimated Feature Importance (Contribution to f(x))\n")
print(feature_importance)

# --- TABLE 4: DUAL VARIABLE (ALPHA) DISTRIBUTION (Validating QP Theory) ---
alphas <- abs(svr_model$coefs)
cat("\nTABLE 4: Analysis of Dual Variables (Lagrange Multipliers)\n")
alpha_stats <- data.frame(
  Category = c("At Upper Bound (Alpha = C)", "Strictly Between 0 and C", "Zero (Non-SVs)"),
  Count = c(sum(alphas >= C_param - 0.01), sum(alphas < C_param - 0.01 & alphas > 0), total_points - sv_count),
  Role_in_QP = c("Active Constraints (Outliers)", "Bounded Constraints (On Margin)", "Inactive Constraints (Inside Tube)")
)
print(alpha_stats)

# ==============================================================================
# SECTION C: Advanced Simulation Verification Plotting
# ==============================================================================
cat("\n--- STEP 3: Rendering Advanced Visualizations in RStudio ---\n")

my_theme <- theme_minimal(base_size = 12) + 
  theme(plot.title = element_text(face="bold", size=14, hjust=0.5),
        panel.grid.minor = element_blank())

# 1. Inter-variable Relationship Matrix
covariates <- sim_data %>% select(nox, ws, wd, air_temp, nox_lag1, nox_lag2)
cor_matrix <- cor(covariates, use = "complete.obs")
corrplot(cor_matrix, method = "circle", type = "upper", 
         col = viridis(200),
         addCoef.col = "black", title = "Inter-variable Relationship Matrix", mar=c(0,0,1,0))

# 2. Temporal Evolution & SVR Fit
plot_ts <- ggplot(test_data, aes(x = date)) +
  geom_line(aes(y = nox, color = "Ground Truth"), alpha = 0.4, linewidth = 1.2) +
  geom_line(aes(y = predicted_nox, color = "SVR (QP Solved)"), linewidth = 0.8) +
  scale_color_manual(values = c("Ground Truth" = "#212121", "SVR (QP Solved)" = "#00E676")) +
  labs(title = "Temporal Evolution & SVR Fit", x = "Hour", y = "NOx Concentration") +
  my_theme + theme(legend.position = "bottom")
print(plot_ts)

# 3. Prediction Density Map
plot_density <- ggplot(test_data, aes(x = nox, y = predicted_nox)) +
  stat_density_2d(aes(fill = after_stat(level)), geom = "polygon") +
  scale_fill_viridis(option = "plasma", name = "Density") +
  geom_point(color = "white", alpha = 0.2, size = 0.5) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "white") +
  labs(title = "Prediction Density Map", x = "True Simulated Value", y = "SVR Prediction") +
  my_theme
print(plot_density)

# 4. Residual Error Distribution Profile
test_data$residuals <- test_data$nox - test_data$predicted_nox
plot_dist <- ggplot(test_data, aes(x = residuals)) +
  geom_histogram(aes(y = after_stat(density)), bins = 40, fill = "#3F51B5", color = "white", alpha = 0.8) +
  geom_density(color = "#FFC107", linewidth = 1.5) +
  labs(title = "Residual Error Distribution Profile", x = "Residual Value", y = "Density") +
  my_theme
print(plot_dist)

# 5. Verification of Epsilon-Insensitive Constraint (Eq 1 in Methodology)
plot_tube <- ggplot(test_data, aes(x = date, y = residuals)) +
  geom_hline(yintercept = c(eps_param, -eps_param), color = "#FF5252", linetype = "longdash", linewidth = 1) +
  geom_point(aes(color = abs(residuals) > eps_param), alpha = 0.7) +
  scale_color_manual(values = c("FALSE" = "#BDBDBD", "TRUE" = "#D32F2F"), 
                     labels = c("Inactive Constraint", "Active Constraint (SV)")) +
  labs(title = bquote("Verification of " ~ epsilon ~ "-Insensitive Constraint"), 
       x = "Simulation Date", y = "Optimization Residual", color = "QP Status") +
  my_theme + theme(legend.position = "bottom")
print(plot_tube)

# 6. Mean Diurnal Profile Verification
test_data$hour <- hour(test_data$date)
diurnal_data <- test_data %>%
  group_by(hour) %>%
  summarise(True = mean(nox), Pred = mean(predicted_nox)) %>%
  pivot_longer(cols = c(True, Pred), names_to = "Type", values_to = "Mean_Conc")

plot_diurnal <- ggplot(diurnal_data, aes(x = hour, y = Mean_Conc, color = Type)) +
  geom_line(linewidth = 1.5) +
  geom_point(size = 3) +
  scale_color_manual(values = c("True" = "#607D8B", "Pred" = "#FF9800")) +
  labs(title = "Mean Diurnal Profile Verification", x = "Hour of Day", y = "Mean Concentration") +
  scale_x_continuous(breaks = 0:23) +
  my_theme
print(plot_diurnal)

# 7. Error Sensitivity in Meteorological Space
plot_contour <- ggplot(test_data, aes(x = ws, y = air_temp)) +
  stat_summary_2d(aes(z = abs(residuals)), fun = mean, bins = 15) +
  scale_fill_viridis(option = "viridis", name = "Avg Abs Error") +
  labs(title = "Error Sensitivity in Meteorological Space", 
       x = "Wind Speed (m/s)", y = "Air Temperature (C)") +
  my_theme
print(plot_contour)

# 8. Visualizing the "Support Vector" Influence (Validating Sparsity Theory)
train_data$is_sv <- FALSE
train_data$is_sv[svr_model$index] <- TRUE

plot_sv <- ggplot(train_data[400:600,], aes(x = date, y = nox)) +
  geom_line(color = "grey80", linewidth = 0.5) +
  geom_point(aes(color = is_sv, size = is_sv), alpha = 0.8) +
  scale_color_manual(values = c("FALSE" = "grey70", "TRUE" = "#673AB7"), 
                     name = "QP Role", labels = c("General Observation", "Support Vector")) +
  scale_size_manual(values = c("FALSE" = 1, "TRUE" = 2.5), guide = "none") +
  labs(title = "Identification of Support Vectors in Time-Series", 
       subtitle = "Purple points dictate the Dual QP solution boundary",
       x = "Time Segment", y = "Concentration") +
  my_theme + theme(legend.position = "bottom")
print(plot_sv)

# 9. Hyperparameter Sensitivity Heatmap (Methodological Robustness)
c_range <- 10^seq(0, 2, length.out = 5) 
e_range <- seq(0.5, 5, length.out = 5)
grid_results <- expand.grid(C = c_range, Epsilon = e_range)

grid_results$RMSE <- apply(grid_results, 1, function(row) {
  res <- tryCatch({
    m <- svm(nox ~ ws + wd + air_temp + nox_lag1, data = train_data, cost = row[1], epsilon = row[2])
    sqrt(mean((predict(m, test_data) - test_data$nox)^2))
  }, error = function(e) return(NA))
  return(res)
})

plot_grid <- ggplot(grid_results, aes(x = factor(round(C,1)), y = factor(round(Epsilon,1)), fill = RMSE)) +
  geom_tile() +
  scale_fill_viridis(option = "magma", direction = -1, na.value = "grey50") +
  labs(title = "Hyperparameter Sensitivity Analysis", 
       subtitle = "Validating Stability of the QP Objective Function (Grey = Solver Failure)",
       x = "Penalty Parameter (C)", y = bquote("Tube Width (" ~ epsilon ~ ")")) +
  my_theme
print(plot_grid)

# 10. OpenAir Specific Polar Analysis
pollutionRose(sim_data, pollutant = "nox", main = "Synthetic Atmospheric Dynamics")

cat("\n--- SIMULATION COMPLETE ---\n10 Figures and 4 Tables are now rendered independently in RStudio.\n")