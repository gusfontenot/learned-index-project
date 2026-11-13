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

    def route(self, key, num_keys):
        # Using the first stage prediction to choose a leaf model
        predicted_position = self.stage1.predict(key)
        model_index = int(predicted_position * self.num_leaf_models / num_keys)

        return max(0, min(model_index, self.num_leaf_models - 1))

    def train(self, keys):
        # Trainingh the first stage and assigning the keys to the leaf models
        keys = np.asarray(keys, dtype=np.float64)

        if(keys.ndim != 1 or len(keys) == 0):
            raise ValueError("The keys must be a 1d nonempty array")

        if(np.any(keys[1:] < keys[:-1])):
            raise ValueError("The keys must be sorted")

        positions = np.arange(len(keys))

        self.stage1.train(keys, positions)

        leaf_keys = [[] for _ in range(self.num_leaf_models)]
        leaf_positions = [[] for _ in range(self.num_leaf_models)]

        for key, position in zip(keys, positions):
            model_index = self.route(key, len(keys))
            leaf_keys[model_index].append(key)
            leaf_positions[model_index].append(position)

        for i in range(self.num_leaf_models):
            if leaf_keys[i]:
                self.leaf_models[i].train(
                    leaf_keys[i],
                    leaf_positions[i]
                )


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
