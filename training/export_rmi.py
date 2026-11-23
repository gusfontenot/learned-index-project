import json
import math
from pathlib import Path
from training.train_rmi import RMI

#Exporting a trained RMI model to a JSON file
def export_rmi(rmi, output_path):
    #checking whether or not the RMI has been trained
    if rmi.num_keys == 0:
        raise ValueError("RMI must be trained before exporting")

    #Storing the basic model info
    model_data = {
        "format_version": 1,
        "num_keys": int(rmi.num_keys),
        "num_leaf_models": int(rmi.num_leaf_models),

        "prediction_rules": {
            "routing": "truncate_toward_zero_then_clamp",
            "leaf_prediction": "floor_then_clamp",
            "search_bounds": "inclusive",
            "empty_leaf": "full_dataset_search"
        },

        # Exporting the first stage routing model
        "stage1": {
            "slope": float(rmi.stage1.slope),
            "intercept": float(rmi.stage1.intercept)
        },

        #Storing the second stage models
        "leaf_models": []
    }

    #Exporting each leaf model
    for i, model in enumerate(rmi.leaf_models):
        bounds = rmi.error_bounds[i]

        leaf_data = {
            "model_index": i,
            "slope": float(model.slope),
            "intercept": float(model.intercept),
            "is_empty": bounds is None,
            "min_error": None if bounds is None else int(bounds[0]),
            "max_error": None if bounds is None else int(bounds[1])
        }

        model_data["leaf_models"].append(leaf_data)

    # Rejecting any invalid float point model params
    all_models = [model_data["stage1"]] + model_data["leaf_models"]

    for model in all_models:
        if not math.isfinite(model["slope"]):
            raise ValueError("The model slope must be finite")

        if not math.isfinite(model["intercept"]):
            raise ValueError("The model intercept must be finite")

    # Creating an output directory if it is necessary
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    #Writing the model params to JSON
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(model_data, file, indent=4, allow_nan=False)

    print(f"RMI model has been exported to: {output_path}")

    return model_data

# Load an exported RMI model from JSON without retraining
def load_rmi(input_path):
    input_path = Path(input_path)

    # Read exported JSON file
    with input_path.open("r", encoding="utf-8") as file:
        model_data = json.load(file)

    # Verifying the exported format is correct
    if model_data["format_version"] != 1:
        raise ValueError("Unsupported RMI export format")

    # Retrieving the metadata
    num_keys = int(model_data["num_keys"])
    num_leaf_models = int(model_data["num_leaf_models"])

    if num_keys <= 0:
        raise ValueError("The size of the dataset is not valid")

    if num_leaf_models <= 0:
        raise ValueError("The number of leaf models is not valid")

    if len(model_data["leaf_models"]) != num_leaf_models:
        raise ValueError("The number of leaf models is incorrect")

    #Verifying the prediction conventions are correct
    expected_rules = {
        "routing": "truncate_toward_zero_then_clamp",
        "leaf_prediction": "floor_then_clamp",
        "search_bounds": "inclusive",
        "empty_leaf": "full_dataset_search"
    }

    if model_data.get("prediction_rules") != expected_rules:
        raise ValueError("The prediction rules are unsupported")

    # Creating a new RMI without training it
    rmi = RMI(num_leaf_models=num_leaf_models)
    rmi.num_keys = num_keys

    # Restoring the stage one model here
    rmi.stage1.slope = float(model_data["stage1"]["slope"])
    rmi.stage1.intercept = float(model_data["stage1"]["intercept"])

    # Restore the second stage models
    for i, leaf_data in enumerate(model_data["leaf_models"]):
        if leaf_data["model_index"] != i:
            raise ValueError("The leaf model index is incorrect")

        model = rmi.leaf_models[i]
        model.slope = float(leaf_data["slope"])
        model.intercept = float(leaf_data["intercept"])

        #Restoring the error bounds
        if leaf_data["is_empty"]:
            if(leaf_data["min_error"] is not None or leaf_data["max_error"] is not None):
                raise ValueError("An empty leaf cannot have error bounds")

            rmi.error_bounds[i] = None

        else:
            if(leaf_data["min_error"] is None or leaf_data["max_error"] is None):
                raise ValueError("A nonempty leaf must have error bounds")

            min_error = int(leaf_data["min_error"])
            max_error = int(leaf_data["max_error"])

            if min_error > max_error:
                raise ValueError("The error bounds are not valid")

            rmi.error_bounds[i] = (min_error, max_error)

    # Rejecting any invalid float point params
    all_models = [rmi.stage1] + rmi.leaf_models

    for model in all_models:
        if not math.isfinite(model.slope):
            raise ValueError("The model slope has to be finite")

        if not math.isfinite(model.intercept):
            raise ValueError("The model intercept has t0 be finite")

    return rmi


if __name__ == "__main__":
    import numpy as np
    from training.train_rmi import RMI

    #Using the original test dataset
    keys = np.array([10, 20, 33, 55, 77, 100])

    #Training the two stage RMI
    rmi = RMI(num_leaf_models=3)
    rmi.train(keys)

    #Exporting the trained model params
    export_rmi(rmi, "models/rmi_parameters.json")