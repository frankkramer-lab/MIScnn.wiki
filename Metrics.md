A loss function or metric (or objective function, or optimization score function) is a scoring function to evaluate the current predictive power and performance of a model.

A loss function is required for training and have to be decreasing, if the model performance is increasing. During the training process, the neural network model varies weights of its neurons and tries to optimize the loss function to be as small as possible. A model can only use one loss function.

Metrics are for user evaluation in order to give insights on the training process or the current performance status of the model. It is possible to pass multiple metrics to the model.

MIScnn loss functions and metrics are based on Keras loss/metric functions.  
Any loss or metric function defined in Keras, in miscnn.neural_network.metrics or any custom function, which follows the Keras metric guidelines, can be used in MIScnn.

## Usage of loss functions and metrics

The loss function and metrics can be defined at the neural network model class initialization.  
It is possible to pass the desired loss function with the 'loss' tag and the metrics within a standard python list with the 'metrics' tag.

If no loss or metrics are provided, MIScnn uses the Tversky loss function and no metrics as default.

```python
# Import desired loss functions or metrics
from miscnn.neural_network.metrics import tversky_loss, dice_soft
import keras

# Add the loss function & metrics to the neural network model
model = Neural_Network(preprocessor=pp,
                       loss=tversky_loss,
                       metrics=[dice_soft, keras.losses.categorical_crossentropy])
```

## Available loss functions and metrics provided by MIScnn

#### Tversky loss

description 1 sentence  
reference to tversky paper

```python
from miscnn.neural_network.metrics import tversky_loss
model = Neural_Network(preprocessor=pp, loss=tversky_loss)
```

#### Sum of Tversky loss and Cross-entropy

description 1 sentence  
reference to isensee  DSC and cross-entropy paper

```python
from miscnn.neural_network.metrics import tversky_crossentropy
model = Neural_Network(preprocessor=pp, loss=tversky_crossentropy)
```

#### Dice Similarity Coefficient

asd

```python
asd
```

#### Soft Dice Similarity Coefficient

asd

```python
asd
```

#### Sum of Soft Dice Similarity Coefficient and Cross-entropy

asd

```python
asd
```
