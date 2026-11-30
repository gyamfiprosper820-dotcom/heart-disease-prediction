
let model = null;

const resultBox = document.getElementById("result");
const statusBox = document.getElementById("model-status");

const predictButton = document.getElementById("predict-btn");
const clearButton = document.getElementById("clear-btn");

const fieldIds = [
  "age",
  "sex",
  "blood_pressure",
  "cholesterol",
  "bmi",
  "smoker",
  "diabetes",
  "physical_activity",
  "family_history",
  "stress_level"
];

const labels = {
  age: "Age",
  sex: "Sex",
  blood_pressure: "Blood pressure",
  cholesterol: "Cholesterol",
  bmi: "BMI",
  smoker: "Smoker",
  diabetes: "Diabetes",
  physical_activity: "Physical activity",
  family_history: "Family history",
  stress_level: "Stress level"
};

// Display prediction results
function showResult(html, isError = false) {

  resultBox.innerHTML = html;

  resultBox.classList.remove("hidden");

  resultBox.classList.toggle("error", isError);

}

// Load the trained KNN model
async function loadModel() {

  try {

    statusBox.textContent = "Loading classification model...";

    const response = await fetch("model/heart_model.json");

    if (!response.ok) {
      throw new Error("HTTP " + response.status);
    }

    model = await response.json();

    statusBox.textContent = "Classification model loaded successfully.";

    statusBox.classList.remove("error");

    predictButton.disabled = false;

  } catch (error) {

    statusBox.textContent = "Unable to load the classification model.";

    statusBox.classList.add("error");

    showResult(
      "Could not load the model file. Please run the website using VS Code Live Server and check that model/heart_model.json exists.",
      true
    );

    console.error(error);

  }

}

// Read and validate patient information
function readInputs() {

  const values = [];

  for (const feature of model.features) {

    const raw = document.getElementById(feature).value;

    if (raw === "") {
      throw new Error("Please fill in every box.");
    }

    // Encode categorical values
    if (model.encoding[feature]) {

      const encoded = model.encoding[feature][raw];

      if (encoded === undefined) {
        throw new Error(`Invalid selection for ${labels[feature]}.`);
      }

      values.push(encoded);

    } else {

      const value = parseFloat(raw);

      if (isNaN(value)) {
        throw new Error(`Please enter a valid value for ${labels[feature]}.`);
      }

      const [min, max] = model.ranges[feature];

      if (value < min || value > max) {

        throw new Error(
          `${labels[feature]} should be between ${min} and ${max} (the range the model was trained on).`
        );

      }

      values.push(value);

    }

  }

  return values;

}

// K-Nearest Neighbours prediction algorithm
function predictKNN(rawValues) {

  // Standardise input using the training data scaler
  const scaled = rawValues.map(
    (v, i) => (v - model.scaler_mean[i]) / model.scaler_scale[i]
  );

  // Calculate Euclidean distances
  const distances = model.X_train.map((row, index) => {

    let sum = 0;

    for (let i = 0; i < row.length; i++) {

      sum += (row[i] - scaled[i]) ** 2;

    }

    return {
      distance: Math.sqrt(sum),
      label: model.y_train[index]
    };

  });

  // Sort distances from nearest to farthest
  distances.sort((a, b) => a.distance - b.distance);

  // Select the K nearest neighbours
  const neighbours = distances.slice(0, model.k);

  // Count the votes
  const votes = {};

  model.classes.forEach((c) => {
    votes[c] = 0;
  });

  neighbours.forEach((n) => {
    votes[n.label]++;
  });

  // Select the class with the highest votes
  let winner = model.classes[0];

  model.classes.forEach((c) => {

    if (votes[c] > votes[winner]) {
      winner = c;
    }

  });

  return {
    winner,
    votes
  };

}

// Predict button
predictButton.addEventListener("click", () => {

  if (!model) {

    showResult(
      "The model has not loaded yet. Please wait a moment and try again.",
      true
    );

    return;

  }

  try {

    const values = readInputs();

    const { winner, votes } = predictKNN(values);

    // Display the model's classification
    const headline = winner === 1
      ? "Heart disease likely"
      : "Heart disease unlikely";

    showResult(

      `<strong>Model Prediction: ${headline}</strong>` +

      `<small>
        Votes from the ${model.k} nearest patients:<br>
        Heart disease: ${votes[1]} of ${model.k}<br>
        No heart disease: ${votes[0]} of ${model.k}
      </small>`

    );

  } catch (error) {

    showResult(error.message, true);

  }

});

// Clear button
clearButton.addEventListener("click", () => {

  fieldIds.forEach((id) => {

    document.getElementById(id).value = "";

  });

  resultBox.classList.add("hidden");

  resultBox.classList.remove("error");

});

// Start loading the model
loadModel();
