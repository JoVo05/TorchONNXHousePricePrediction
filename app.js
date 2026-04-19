let session;

const mean = [
    3.87,   // Median income of people in the area
    28.6,   // Average age of houses in the area
    5.43,   // Average number of rooms per house
    1.10,   // Average number of bedrooms per house
    1425,   // Total number of people in the area
    3.0,    // Average number of people per household
    35.6,   // Latitude
    -119.5  // Longitude
];


const scale = [
    1.9,
    12.4,
    2.1,
    0.3,
    1132,
    1.2,
    2.1,
    2.0
];

//loads the onnx model 
async function loadModel() {
    try {
        session = await ort.InferenceSession.create("./PricePredict.onnx");
        console.log("Model loaded successfully");

        console.log("Inputs:", session.inputNames);
        console.log("Outputs:", session.outputNames);
    } catch (err) {
        console.error("Failed to load model:", err);
    }
}

loadModel();


async function predict() {
    if (!session) {
        alert("Model not loaded yet. Please wait.");
        return;
    }

    // get raw inputs
    const rawInput = [
        parseFloat(document.getElementById("f1").value),
        parseFloat(document.getElementById("f2").value),
        parseFloat(document.getElementById("f3").value),
        parseFloat(document.getElementById("f4").value),
        parseFloat(document.getElementById("f5").value),
        parseFloat(document.getElementById("f6").value),
        parseFloat(document.getElementById("f7").value),
        parseFloat(document.getElementById("f8").value),
    ];

    

        //applies standard scalars to the raw data to normalize it before feeding it to the model

    const inputData = rawInput.map((val, i) =>
        (val - mean[i]) / scale[i]
    );

    // converts the normalized data into a tensor
    const tensor = new ort.Tensor(
        "float32",
        Float32Array.from(inputData),
        [1, 8]
    );

    try {
        // Run inference
        const results = await session.run({
            input1: tensor 
        });

        const output = results.output1.data[0];

        const value = output * 100000;

        document.getElementById("result").innerText =
            "Predicted House Value: $" +
            value.toLocaleString(undefined, {
                maximumFractionDigits: 0
            });

    } catch (err) {
        console.error("Inference error:", err);
    }
}