import numpy as np
import random
import time

def brightness_to_char(brightness):
        if brightness < 100:
            return "."
        elif brightness < 200:
            return "o"
        else:
            return "@"
        
# Parameter initializations
def LeCun(columns, rows):
    arr = []
    for i in range(columns):
        arr.append(np.random.normal(0, 1/rows, rows))
    return np.array(arr)

def He(columns, rows):
    arr = []
    for i in range(columns):
        arr.append(np.random.normal(0, np.sqrt(2/rows), rows))
    return np.array(arr)

class DataLoader:
    def __init__(self, images, labels, num):
        self.images = []
        self.labels = []

        # import training images and labels
        self.image_file = open(images, "rb")
        self.label_file = open(labels, "rb")

        # headers
        self.image_file.read(16)
        self.label_file.read(8)

        self.image_size = 28
        self.num_images = num # 60k for training, 10k for testing

        # each image
        for i in range(self.num_images):
            image_buf = self.image_file.read(self.image_size * self.image_size)
            image_data = np.frombuffer(image_buf, dtype=np.uint8)
            label_buf = self.label_file.read(1)
            label_data = np.frombuffer(label_buf, dtype=np.uint8)

            self.images.append(input_norm(image_data.astype(np.float64)))
            self.labels.append(label_data)

    def outputImage(self, num):
        image = self.images[num]
        for i in range(self.image_size):
            for j in range(self.image_size):
                print(brightness_to_char(image[self.image_size * i + j]), end = "")
            print()

class N:
    def __init__(self, input_size, hidden_sizes, output_size, activation, activation_last):
        hidden_layers = len(hidden_sizes)
        self.layers = hidden_layers + 1 # my definition for num layers
        self.weights = []
        self.biases = []
        self.neurons = [0] * (self.layers + 1)
        self.activation = activation
        self.activation_last = activation_last

        for i in range(hidden_layers): # initializing weights via He initialization
            if i == 0:
                self.weights.append(He(hidden_sizes[i], input_size))
            else:
                self.weights.append(He(hidden_sizes[i], hidden_sizes[i-1]))
        self.weights.append(He(output_size, hidden_sizes[-1]))

        for i in range(hidden_layers): # initializing biases to 0
            self.biases.append(np.zeros([hidden_sizes[i], 1]))
        self.biases.append(np.zeros([output_size, 1]))

    #def write(self, filename):


    #def read(self, filename):
        

    def forward_compute(self, input, batch_size = 1): # feed input into network
        self.neurons[0] = input
        for i in range(self.layers):
            next = np.matmul(self.weights[i], self.neurons[i]) + np.tile(self.biases[i], (1, batch_size))
            if (i == self.layers - 1):
                next = self.activation_last(next)
            else:
                next = self.activation(next)
            self.neurons[i+1] = next
        return self.neurons[self.layers]
    
    def loss_MSE(self, output, ans, batch_size = 1): # loss = 0.5sum[(output - actual)^2]
        output_size = output.shape[0]
        loss = 0
        dloss = np.zeros([output_size, batch_size])
        for i in range(batch_size):
            mse = 0
            for j in range(output_size):
                if (j == ans[i]):
                    mse += (1 - output[j, i]) ** 2
                    dloss[j, i] = (output[j, i] - 1)
                else:
                    mse += output[j, i] ** 2
                    dloss[j, i] = output[j, i]
            loss += mse
        loss /= (2 * batch_size)
        dloss /= batch_size
        return (loss, dloss)
    
    def loss_softmaxCE(self, output, ans, batch_size = 1): #loss = -sum[actual * log(output)]
        loss = 0
        ansmatrix = np.zeros([output.shape[0], batch_size])
        for i in range(batch_size):
            ansmatrix[ans[i], i] = 1
            loss += -np.log(output[ans[i], i])
        loss /= batch_size
        dloss = output - ansmatrix
        return(loss[0], dloss)
    
    def dsigmoid(self, i):
        return np.multiply(self.neurons[i+1], (1 - self.neurons[i+1]))
    
    def dsoftmax(self, i):
        return self.neurons[i+1] * 0 + 1
    
    def drelu(self, i):
        f = np.vectorize(lambda x: 1 if x > 0 else 0)
        return f(self.neurons[i+1])

    def dleakyrelu(self, i):
        f = np.vectorize(lambda x: 1 if x > 0 else 0.01)
        return f(self.neurons[i+1])

    def backprop(self, dloss, dactivation_function, d_activation_function_last, step_size): # backpropogation
        dprevious = dloss
        for i in range(self.layers - 1, -1, -1):
            if (i == self.layers - 1):
                dactivation = d_activation_function_last(i)
            else:
                dactivation = dactivation_function(i)
            dbiases = np.multiply(dactivation, dprevious)
            dneurons = np.matmul(self.weights[i].T, dbiases)
            dprevious = dneurons
            dweights = np.matmul(dbiases, self.neurons[i].T)
            self.weights[i] -= step_size * dweights
            self.biases[i] -= step_size * np.sum(dbiases, axis=1).reshape(dbiases.shape[0], 1)

    def train(self, dactivation, dactivation_last, loss_function, input, ans, step_size, batch_size = 1): # training process
        output = self.forward_compute(input, batch_size)
        loss = loss_function(output, ans, batch_size)
        self.backprop(loss[1], dactivation, dactivation_last, step_size)
        return loss[0]

# Activation functions
sigmoid = np.vectorize(lambda x: 1 / (1 + np.exp(-1 * x)))
relu = np.vectorize(lambda x: x if x > 0 else 0)
leakyrelu = np.vectorize(lambda x: x if x > 0 else 0.01 * x)
id = lambda x: x
def softmax(v):
    maxes = np.tile(np.max(v, axis = 0), (v.shape[0], 1))
    sum = np.sum(np.exp(v - maxes), axis = 0)
    logsum = maxes[0] + np.log(sum)
    return np.exp(v - np.tile(logsum, (v.shape[0], 1)))

# Normalizing the MNIST dataset
def input_norm(arr):
    return (arr/255 - 0.1307) / 0.3081

# Loading training data
train_image_file = "train-images.idx3-ubyte"
train_label_file = "train-labels.idx1-ubyte"
train_size = 60000
TrainLoader = DataLoader(train_image_file, train_label_file, train_size)

# Training
input_neurons = 784
network = N(input_neurons, [1024], 10, leakyrelu, softmax)
batch = 256
iterations = 10000
t = time.time()
for i in range(iterations):
    nums = [random.randint(0, train_size - 1) for _ in range(batch)] 
    answerlist = [TrainLoader.labels[j] for j in nums]
    images = [TrainLoader.images[j] for j in nums]
    input_matrix = np.column_stack(images)
    loss = network.train(network.dleakyrelu, network.dsoftmax, network.loss_softmaxCE, input_matrix, answerlist, 0.002, batch)
    if (i % 100 == 0):
        print(loss)
print(str(time.time() - t) + " seconds")

# Testing the model
test_image_file = "t10k-images.idx3-ubyte"
test_label_file = "t10k-labels.idx1-ubyte"
test_size = 10000
TestLoader = DataLoader(test_image_file, test_label_file, test_size)
num_correct = 0
for i in range(test_size):
    out = network.forward_compute(np.column_stack([TestLoader.images[i]]))
    if (np.argmax(out, axis=0)[0] == TestLoader.labels[i]):
        num_correct += 1
print(str(num_correct) + "/" + str(test_size))

# To do: save the network via file read/write?

# First attempt: 9199/10000 (LeCun + sigmoid + MSE, hidden = [1024], 1000 iterations of batch size 256, LR = 0.01)
# 9563/10000 after changing LR to 0.1
# LEAKY RELU IMPLEMENTED (sigmoid fails with 2+ hidden layers due to vanishing gradients)
# 9684/10000 with leaky relu activation and LR = 0.001
# 9873/10000 running 10000 iterations after adding another hidden layer of 1024 with LR = 0.01
# 9869/10000 with only one 512 hidden layer, LR = 0.0015, 20000 iterations
# FINALLY GOT SOFTMAX + CROSS ENTROPY WORKING (for mnist doesn't seem to outperform in long run)
# 9722/10000 with leaky relu + softmax CE, hidden = [512], 500 iterations in 13.6 seconds (LR = 0.00002)
# 9776/10000 bumping up to 2000 iterations in 59.9 sec
# 9833/10000 bumping up to 10000 iterations
# NORMALIZED INPUTS + HE INIT (again only a very marginal improvement)
# 9742/10000 in 13.5 seconds after normalizing inputs + He init (LR = 0.0024)
# Seems the best possible accuracy with this basic MLP system is 98% at max, and 97% with only a couple epochs 