import json
import math
from pathlib import Path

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