import numpy as np

class LinearModel:
    # Linear regression model that predicts positions of keys within sorted datasets

    def __init__(self):
        self.slope = 0.0
        self.intercept = 0.0

    def train(self, keys, positions):
        # Train the model with integer keys and corresponding positions

        keys = np.asarray(keys, dtype=np.float64)
        positions = np.asarray(positions, dtype=np.float64)

        if(keys.ndim != 1 or positions.ndim != 1):
            raise ValueError("The keys and positions must be 1d arrays")

        if(len(keys) != len(positions) or len(keys) == 0):
            raise ValueError("The keys and positions have to have equal lengths that are greater than zero")

        mean_x = np.mean(keys)
        mean_y = np.mean(positions)
        numerator = np.sum((keys - mean_x) * (positions - mean_y))
        denominator = np.sum((keys - mean_x) ** 2)

        if(denominator == 0):
            self.slope = 0.0
            self.intercept = float(mean_y)
        else:
            self.slope = float(numerator/denominator)
            self.intercept = float(mean_y - self.slope * mean_x)

    def predict(self, key):
        # Predicting the approximated position of the key
        return self.slope * float(key) + self.intercept

class RMI:
    # This is the two stage Recursive Model Index (RMI)
    # The first stage will route keys to the second stage regression models

    def __init__(self, num_leaf_models=3):
        if num_leaf_models < 1:
            raise ValueError("Must have atleast one leaf model")

        self.num_leaf_models = num_leaf_models
        self.stage1 = LinearModel()
        self.leaf_models = [LinearModel() for _ in range(num_leaf_models)]
        self.error_bounds = [None]*num_leaf_models
        self.num_keys = 0

    def route(self, key, num_keys):
        # Using the first stage prediction to choose a leaf model
        predicted_position = self.stage1.predict(key)
        model_index = int(predicted_position * self.num_leaf_models / num_keys)

        return max(0, min(model_index, self.num_leaf_models - 1))

    def predicted_position(self, key, model_index):
        # Predicting the int position of the key using the second stage mdoel
        if self.num_keys == 0:
            raise ValueError("RMI must be trained before this.")

        if not 0 <= model_index < self.num_leaf_models:
            raise ValueError("Invalid leaf model index.")

        prediction = self.leaf_models[model_index].predict(key)
        position = int(np.floor(prediction))
        return max(0, min(position, self.num_keys - 1))

    # Training the first stage and assigning the keys to the leaf models
    def train(self, keys):
        # Preserving the original int values before converting to float64
        keys = np.asarray(keys)

        if keys.ndim != 1 or len(keys) == 0:
            raise ValueError("The keys must be a 1d nonempty array")

        # Verifying that the keys are ints
        if keys.dtype.kind not in ("i", "u"):
            raise ValueError("The RMI requires int keys")

        #Verifying that the keys are sorted
        if np.any(keys[1:] < keys[:-1]):
            raise ValueError("The keys must be sorted")

        # Checking that ints are within the supported range
        max_exact_integer = 2**53

        if (int(keys[0]) < -max_exact_integer or int(keys[-1]) > max_exact_integer):
            raise ValueError("The keys are not in the supported float64 int range")

        # Converting the keys to float64 after validating the precision
        keys = keys.astype(np.float64)

        self.num_keys = len(keys)
        self.error_bounds = [None] * self.num_leaf_models

        positions = np.arange(len(keys))

        #Training the first stage model
        self.stage1.train(keys, positions)

        #Creating the lists for the leaf models
        leaf_keys = [[] for _ in range(self.num_leaf_models)]
        leaf_positions = [[] for _ in range(self.num_leaf_models)]

        # Assigning the keys to their corresponding leaf models
        for key, position in zip(keys, positions):
            model_index = self.route(key, len(keys))
            leaf_keys[model_index].append(key)
            leaf_positions[model_index].append(position)

        # Training the second stage leaf models
        for i in range(self.num_leaf_models):
            if leaf_keys[i]:
                self.leaf_models[i].train(leaf_keys[i], leaf_positions[i])

        # Calculating the prediction error bounds
        for i in range(self.num_leaf_models):
            if not leaf_keys[i]:
                continue

            errors = []

            for key, actual_position in zip(leaf_keys[i], leaf_positions[i]):
                predicted_position = self.predicted_position(key, i)
                error = int(actual_position - predicted_position)
                errors.append(error)

            # Finding the min and max prediction errors
            min_error = min(errors)
            max_error = max(errors)

            # Storing the bounds for the leaf model
            self.error_bounds[i] = (min_error, max_error)


    def get_search_range(self, key):
        # Returning an inclusive search interval for a key
        if self.num_keys == 0:
            raise ValueError("RMI has to be trained first")

        # Determining which leaf model will handle the key
        model_index = self.route(key, self.num_keys)
        bounds = self.error_bounds[model_index]

        if bounds is None:
            return 0, self.num_keys - 1

        #Predicting the approx position
        predicted_position = self.predicted_position(key, model_index)

        min_error, max_error = bounds
        lower = max(0, predicted_position + min_error)
        upper = min(self.num_keys - 1, predicted_position + max_error)

        return lower, upper



if __name__ == "__main__":
    keys = np.array([10, 20, 33, 55, 77, 100])
    rmi = RMI(num_leaf_models=3)
    rmi.train(keys)

    print("Stage 1 Model:")
    print(f"Slope: {rmi.stage1.slope:.6f}")
    print(f"Intercept: {rmi.stage1.intercept:.6f}")
    print("\nLeaf Model Assignments:")

    for key in keys:
        model_index = rmi.route(key, len(keys))
        print(f"Key {key:3d} -> Leaf Model {model_index}")

    print("\nLeaf Model Parameters:")

    for i, model in enumerate(rmi.leaf_models):
        print(
            f"Leaf {i}: "
            f"Slope = {model.slope:.6f}, "
            f"Intercept = {model.intercept:.6f}"
        )

    print("\nLeaf Model Error Bounds: ")

    for i, bounds in enumerate(rmi.error_bounds):
        print(f"Leaf {i}: {bounds}")

    print("\nPredicted Search Ranges: ")

    for key, actual_position in zip(keys, range(len(keys))):

        lower, upper = rmi.get_search_range(key)

        print(
            f"Key {key:3d} | "
            f"Actual Position: {actual_position} | "
            f"Search Range: [{lower}, {upper}]"
        )

        # Verifying that the actual position is inside the interval
        assert lower <= actual_position <= upper

    print("\nAll search ranges verified successfully")
