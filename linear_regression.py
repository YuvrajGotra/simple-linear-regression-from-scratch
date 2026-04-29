import numpy as np

class SimpleLinearRegression:
    def __init__(self):
        self.coefficient = None
        self.intercept = None
        self.r2score = None
    
    def fit(self, X, y):
        """
            Train the model
        """
        X = X.flatten()
        y = y.flatten()
        
        numerator = np.sum( (X - np.mean(X)) * (y - np.mean(y)) )
        denominator = np.sum((X - np.mean(X)) ** 2)
        self.coefficient = numerator / denominator
        
        self.intercept = np.mean(y) - (self.coefficient * np.mean(X))
        
        # Predicted Value
        y_pred = ((self.coefficient * X) + self.intercept)

        # R2 Score
        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum((y - y_pred) ** 2)
        self.r2score = 1 - (ss_residual / ss_total)
    
    def predict(self, X):
        X = X.flatten()
        return (self.coefficient * X) + self.intercept
        
         
        

    
X_simple = np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1,1)
y_simple = np.array([2,4,5,4,5,7,8,9,10,12])

slr = SimpleLinearRegression()
slr.fit(X_simple, y_simple)

print(f"Coefficient: {slr.coefficient:.2f}")
print(f"Intercept: {slr.intercept:.2f}")
print(f"R² Score: {slr.r2score:.2f}")

prediction = slr.predict(np.array([11]).reshape(-1,1))
print(f"Prediction for 11: {prediction[0]:.2f}")