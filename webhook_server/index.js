const express = require('express');
const axios = require('axios');
const app = express();
const PORT = process.env.PORT || 8000;

app.use(express.json());

app.post('/hackrx/run', async (req, res) => {
  console.log('Webhook triggered');
  const { documents, questions } = req.body;

  console.log('Documents:', documents);
  console.log('Questions:', questions);

  try {
    // Forward request to Flask ML API with auth header
    const mlResponse = await axios.post(
      'http://localhost:5001/ml/predict',
      {
        documents,
        questions,
      },
      {
        headers: {
          Authorization: req.headers['authorization'] || '',
          'Content-Type': 'application/json',
        },
      }
    );

    res.status(200).json({ answers: mlResponse.data });

  } catch (error) {
    console.error('Error calling ML API:', error.message);
    res.status(500).json({ error: 'Failed to get prediction from ML API' });
  }
});

app.listen(PORT, () => {
  console.log(`Webhook listening on http://localhost:${PORT}/hackrx/run`);
});
