#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <sstream>
#include "Network.h"

#include "DiscreteValues.h"

using namespace std;

//Activation functions and their derivatives
double Null(double Input)
{
    return Input;
}
double DERIVATIVE_Null(double Input)
{
    return 1;
}

double Sigmoid(double Input)
{
    return 1 / (1 + pow(2.7182818, -Input));
}
double DERIVATIVE_Sigmoid(double Input)
{
    return pow(pow(2.7182818, -Input) + 1, -2) * pow(2.7182818, -Input);
}

double TanH(double Input)
{
    return (((2) / (1 + pow(2.7182818, -2 * Input))) - 1);
}
double DERIVATIVE_TanH(double Input)
{
    return (1 - pow(TanH(Input), 2));
}

double ReLU(double Input)
{
    if (Input <= 0) { return 0; }

    return Input;
}
double DERIVATIVE_ReLU(double Input)
{
    if (Input <= 0) { return 0; }
    return 1;
}

double Leaky_ReLU(double Input)
{
    if (Input >= 0) { return Input; }
    else { return 0.01 * Input; }
}
double DERIVATIVE_Leaky_ReLU(double Input)
{
    if (Input >= 0) { return 1; }
    else { return 0.01; }
}

double Sine(double Input)
{
    return sin(Input);
}
double DERIVATIVE_Sine(double Input)
{
    return cos(Input);
}

double Cosine(double Input)
{
    return cos(Input);
}
double DERIVATIVE_Cosine(double Input)
{
    return (-1 * sin(Input));
}

//Function to print an error to the terminal
void Neural_Network::Error(string error)
{
    cout << "Error: " << error << endl;
    exit(0);
}

//Converts a double to many ints which represent the bytes making up the double
void Neural_Network::doubleToBytes(double value)
{
    //Copy the bytes of the double into an unsigned char array
    memcpy(byteArray, &value, sizeof(double));

    //Convert each byte to an int and store in the vector
    for (size_t i = 0; i < sizeof(double); i++) byteData[i] = static_cast<int>(byteArray[i]);
}

//Converts ints representing bytes into a double
double Neural_Network::bytesToDouble()
{
    //Stores result
    double value;

    //Copy the bytes from the vector to the byte array
    for (size_t i = 0; i < 8; ++i) byteArray[i] = static_cast<unsigned char>(byteData[i]);

    //Putting array into double value
    memcpy(&value, byteArray, sizeof(double));

    return value;
}

//For generating random numbers for weights and biases
//low <= rand() < high
double Neural_Network::random_generator()
{
    int high_range = Rand_High_Range * Rand_Decimal_Multiplier;
    int low_range = Rand_Low_Range * Rand_Decimal_Multiplier;
    double random = (rand() % (high_range - low_range)) / Rand_Decimal_Multiplier;

    return (random + Rand_Low_Range);
}

//Constructor for initial start up sequence
Neural_Network::Neural_Network()
{
    //Adding activation functions and their derivatives to the vectors below
    Activation_Function.push_back(Null);            //0         Null has to stay zero or bad things will come
    Activation_Function.push_back(Sigmoid);         //1
    Activation_Function.push_back(TanH);            //2
    Activation_Function.push_back(ReLU);            //3
    Activation_Function.push_back(Leaky_ReLU);      //4
    Activation_Function.push_back(Sine);            //5
    Activation_Function.push_back(Cosine);          //6

    D_Activation_Function.push_back(DERIVATIVE_Null);
    D_Activation_Function.push_back(DERIVATIVE_Sigmoid);
    D_Activation_Function.push_back(DERIVATIVE_TanH);
    D_Activation_Function.push_back(DERIVATIVE_ReLU);
    D_Activation_Function.push_back(DERIVATIVE_Leaky_ReLU);
    D_Activation_Function.push_back(DERIVATIVE_Sine);
    D_Activation_Function.push_back(DERIVATIVE_Cosine);

    //Setting byte data vector to a size of 8 (compiler doesn't let me do this in .h file)
    for (int i = 0; i < sizeof(double); i++) byteData.push_back(0);
}

//Adding A layer to the network, for the first layer only nodes are added, for all other layers connecting weights and biases are added
void Neural_Network::ADD_Layer(int number_of_nodes, int activation_function)
{
    // Creating temp_node_list and temp_bias_list
    vector<long double> temp_node_list(number_of_nodes, 0);
    vector<double> temp_bias_list(number_of_nodes, No_Rand_Default_Value_Biases);

    // Creating a temp_layer so I can add layers to the network
    LAYER temp_layer;

    //The first layer has to be set up a little different so that's done in this code which will only run when the first ADD_Layer is called
    if (Start_accessed)
    {
        //Adding activation function to first layer
        Act_Func_Selection.push_back(activation_function);

        temp_layer.Node_list = temp_node_list;
        temp_layer.Node_list_UnActivated = temp_node_list;

        Network.push_back(temp_layer);
    }

    else
    {
        //Adding activation function to layer
        Act_Func_Selection.push_back(activation_function);

        // Creating temp_weight_list to add the weights to the node list and initilizing each weight to the value of 1
        // The length of the columbs of the vector corresponds to the number of nodes being added,
        //   the length of rows corresponds to the number nodes in the previous layer
        vector<vector<double>> temp_weight_list(number_of_nodes, vector<double>(Network[Network.size() - 1].Node_list.size(), No_Rand_Default_Value_Weights));

        //Randomizing each of the weight and bias values in the network layer if the user chooses sets Rand_On to true
        if (Rand_On)
        {
            //temp_weight_list.size() is the same as temp_bias_list.size() so I can use one loop for both
            for (int i = 0; i < temp_weight_list.size(); i++)
            {
                temp_bias_list[i] = random_generator();
                for (int x = 0; x < temp_weight_list[i].size(); x++) { temp_weight_list[i][x] = random_generator(); }
            }
        }

        // Creating a temp_node_list to add a layer to the network
        LAYER temp_layer;
        temp_layer.Node_list = temp_node_list;
        temp_layer.Node_list_UnActivated = temp_node_list;
        temp_layer.Bias_list = temp_bias_list;
        temp_layer.Weight_list = temp_weight_list;

        Network.push_back(temp_layer);

        //Just good practice
        temp_weight_list.clear();
    }

    //Just good practice
    temp_node_list.clear();
    temp_bias_list.clear();

    //This is turned to false so that the code for the first layer is only run once
    Start_accessed = false;
}

//Overloading ADD_Layer function
//Adding A layer to the network in any place except at the beginniner of the network
void Neural_Network::ADD_Layer(int number_of_nodes, int activation_function, int position_in_network)
{
    if (position_in_network <= 0)
    {
        cout << endl << "ERROR 1  ADD_Layer: \"position_in_network\" is 0 or negative" << endl;
        return;
    }
    if (position_in_network >= Network.size())
    {
        cout << endl << "ERROR 2  ADD_Layer: \"position_in_network\" layer does not exist" << endl;
        return;
    }

    /*
    Adding new layer and creating weight that connect that layer to the previous layer
    */

    // Creating temp_node_list and temp_bias_list
    vector<long double> temp_node_list(number_of_nodes, 0);
    vector<double> temp_bias_list(number_of_nodes, No_Rand_Default_Value_Biases);
    vector<vector<double>> temp_weight_list(number_of_nodes, vector<double>(Network[position_in_network - 1].Node_list.size(), No_Rand_Default_Value_Weights));

    //Adding activation function to layer
    Act_Func_Selection.insert(Act_Func_Selection.begin() + position_in_network, activation_function);

    //Randomizing each of the weight and bias values in the network layer if the user chooses sets Rand_On to true
    if (Rand_On)
    {
        //temp_weight_list.size() is the same as temp_bias_list.size() so I can use one loop for both
        for (int i = 0; i < temp_weight_list.size(); i++)
        {
            temp_bias_list[i] = random_generator();
            for (int x = 0; x < temp_weight_list[i].size(); x++) { temp_weight_list[i][x] = random_generator(); }
        }
    }

    // Creating a temp_node_list to add a layer to the network
    LAYER temp_layer;
    temp_layer.Node_list = temp_node_list;
    temp_layer.Node_list_UnActivated = temp_node_list;
    temp_layer.Bias_list = temp_bias_list;
    temp_layer.Weight_list = temp_weight_list;

    //Inserting the new layer
    Network.insert(Network.begin() + position_in_network, temp_layer);

    //Just good practice
    temp_node_list.clear();
    temp_bias_list.clear();
    temp_weight_list.clear();


    /*
    Patching together new node and node in ahead layer
    */

    //Deleting Weight List connecting two layers on either side of where the new layer was added
    Network[position_in_network + 1].Weight_list.clear();

    //Temp Weight Vector to be added to 2D weight vector inbetween the new layer and the ahead layer
    vector<double> Temp_Weight_List;

    for (int i = 0; i < Network[position_in_network].Node_list.size(); i++) { Temp_Weight_List.push_back(No_Rand_Default_Value_Weights); }

    for (int i = 0; i < Network[position_in_network + 1].Node_list.size(); i++) { Network[position_in_network + 1].Weight_list.push_back(Temp_Weight_List); }
}

//Deletes a layer than patches up the weight vectors between the two layers attach to the layer deleted
void Neural_Network::DELETE_Layer(int position_in_network)
{
    if (position_in_network <= 0)
    {
        cout << endl << "ERROR 1  DELETE_Layer: \"position_in_network\" is 0 or negative" << endl;
        return;
    }
    if (position_in_network >= Network.size() - 1)
    {
        cout << endl << "ERROR 2  DELETE_Layer: \"position_in_network\" layer does not exist" << endl;
        return;
    }

    //Deleting Position in Activation Function Selection vection
    Act_Func_Selection.erase(Act_Func_Selection.begin() + position_in_network);

    //Erasing a layer from the network
    Network.erase(Network.begin() + position_in_network);

    //Clearing the weights from the layer ahead of the erase layer so a new one can be constructed
    Network[position_in_network].Weight_list.clear();

    //Temp Weight Vector to be added to 2D weight vector inbetween layers
    vector<double> Temp_Weight_List;

    //Setting up the vector size for the connections to the layer before the erased layer
    for (int i = 0; i < Network[position_in_network - 1].Node_list.size(); i++) { Temp_Weight_List.push_back(No_Rand_Default_Value_Weights); }

    //Adding Temp_Weight_List to the layer ahead of the erase layer
    for (int i = 0; i < Network[position_in_network].Node_list.size(); i++) { Network[position_in_network].Weight_list.push_back(Temp_Weight_List); }
}

//Resets all the networks weight and bias data to random values
void Neural_Network::RESET_Values()
{
    //Using random values to reset weights and biases if Rand_On is true
    if (Rand_On)
    {
        //Going through entire network layer by layer
        for (int i = 0; i < Network.size(); i++)
        {
            //Resetting bias values per layer
            for (int x = 0; x < Network[i].Bias_list.size(); x++) { Network[i].Bias_list[x] = random_generator(); }

            for (int y = 0; y < Network[i].Weight_list.size(); y++)
            {
                for (int x = 0; x < Network[i].Weight_list[y].size(); x++)
                {
                    Network[i].Weight_list[y][x] = random_generator();
                }
            }
        }
    }
    //Using constant values to reset weights and biases if Rand_On is false
    else
    {
        //Going through entire network layer by layer
        for (int i = 0; i < Network.size(); i++)
        {
            //Resetting bias values per layer
            for (int x = 0; x < Network[i].Bias_list.size(); x++) { Network[i].Bias_list[x] = No_Rand_Default_Value_Biases; }

            for (int y = 0; y < Network[i].Weight_list.size(); y++)
            {
                for (int x = 0; x < Network[i].Weight_list[y].size(); x++)
                {
                    Network[i].Weight_list[y][x] = No_Rand_Default_Value_Weights;
                }
            }
        }
    }
}

//Adds n node's to a layer in the network
void Neural_Network::ADD_Node(int position_in_network, int number_of_nodes)
{
    if (position_in_network <= 0 || position_in_network >= Network.size() - 1)
    {
        cout << endl << "ERROR   ADD_Layer: \"position_in_network\" is 0 or negative or is last layer or layer does not exist" << endl;
        return;
    }

    //For updating weight information
    vector<double> Temp_Weight_Vect(Network[position_in_network - 1].Node_list.size(), No_Rand_Default_Value_Weights);

    //Updating the layer that the node is added to
    for (int i = 0; i < number_of_nodes; i++)
    {
        //Adding node and unactivated node to network
        Network[position_in_network].Node_list.push_back(0);
        Network[position_in_network].Node_list_UnActivated.push_back(0);

        //Adding another bias to network for new node
        Network[position_in_network].Bias_list.push_back(0);

        //Updating Weight_list between layer with new node and the previous layer in the network
        Network[position_in_network].Weight_list.push_back(Temp_Weight_Vect);
    }

    //updating the weight connections between layer with the new node and the layer ahead of it
    for (int i = 0; i < Network[position_in_network + 1].Weight_list.size(); i++)
    {
        //Pushing back the number of nodes added
        for (int x = 0; x < number_of_nodes; x++)
        {
            Network[position_in_network + 1].Weight_list[i].push_back(No_Rand_Default_Value_Weights);
        }
    }
}

//Deletes n nodes from a layer of the network
void Neural_Network::DELETE_Node(int position_in_network, int number_of_nodes)
{
    if (position_in_network <= 0 || position_in_network >= Network.size() - 1)
    {
        cout << endl << "ERROR   ADD_Layer: \"position_in_network\" is 0 or negative or is last layer or layer does not exist" << endl;
        return;
    }

    //This is so I don't have to recalculate this value as I use it quite a bit
    int Node_List_size;

    //Deleting Nodes and patching up weights with previous layer
    for (int i = 0; i < number_of_nodes; i++)
    {
        //This needs to be done each loop through because the size of the Node_list decreases through each run through this loop
        Node_List_size = Network[position_in_network].Node_list.size() - 1;

        //Erasing the last node in the layer selected
        Network[position_in_network].Node_list.erase(Network[position_in_network].Node_list.begin() + Node_List_size);
        Network[position_in_network].Node_list_UnActivated.erase(Network[position_in_network].Node_list_UnActivated.begin() + Node_List_size);

        //Erasing the last Bias in the layer selected
        Network[position_in_network].Bias_list.erase(Network[position_in_network].Bias_list.begin() + (Network[position_in_network].Bias_list.size() - 1));

        //Erasing the last 1D vector coresponding between the node deleted and the nodes in the previous layer
        Network[position_in_network].Weight_list.erase(Network[position_in_network].Weight_list.begin() + Node_List_size);
    }

    //Allows me to only have to calculate this values once per Network[position_in_network + 1].Weight_list.size() run
    int Weight_list_size;

    //The reason I go through delete 1 element from the 1D weight vectors, then go through it again, then again is because if I do it this way
    //I don't have to keep calculating the size of the 1D weight vector which I'm removing one element from
    for (int x = 0; x < number_of_nodes; x++)
    {
        //This is the size of each 1D vector in the weight 2D vector
        Weight_list_size = Network[position_in_network].Node_list.size() - 1;

        for (int i = 0; i < Network[position_in_network + 1].Weight_list.size(); i++)
        {
            Network[position_in_network + 1].Weight_list[i].erase(Network[position_in_network + 1].Weight_list[i].begin() + Weight_list_size);
        }
    }
}

// Forward propogating network
void Neural_Network::Forward_Propogate(vector<long double> Values)
{
    //Loading in values for the nodes of the first layer
    Network[0].Node_list = Values;
    Network[0].Node_list_UnActivated = Values;

    //Applying Activation for First set of nodes
    for (int i = 0; i < Network[0].Node_list.size(); i++)
    {
        Network[0].Node_list[i] = Activation_Function[Act_Func_Selection[0]](Network[0].Node_list[i]);
    }

    // Doing all the calculations for forward propogation, starts with second layer in matrix
    for (int i = 1; i < Network.size(); i++)
    {
        // going through each node in a layer
        for (int n = 0; n < Network[i].Node_list.size(); n++)
        {
            Network[i].Node_list[n] = 0;
            Network[i].Node_list_UnActivated[n] = 0;

            //summing together weight * node in the previous layer to get new node value
            for (int x = 0; x < Network[i - 1].Node_list.size(); x++)
            {
                Network[i].Node_list[n] += (Network[i - 1].Node_list[x] * Network[i].Weight_list[n][x]);
            }

            //Adding Bias
            Network[i].Node_list[n] += Network[i].Bias_list[n];

            //Assigning unactivated node to the Node_list_UnActivated variable
            Network[i].Node_list_UnActivated[n] = Network[i].Node_list[n];

            //Applying activation function to node
            Network[i].Node_list[n] = Activation_Function[Act_Func_Selection[i]](Network[i].Node_list[n]);
        }
    }
}

//For Back Propogating the Network
void Neural_Network::Back_Propogate(vector<double> Correct_Output)
{
    //The Back_Storage vector holds the information needed for each layer/step of back propogation
    //The temp_storage vector is used to update the Back_Storage Vector
    vector<long double> Back_Storage, temp_storage;

    //Used for setting up the Back_Storage with the cost functions
    long double Act_Func_Derivative;

    //I use this number a few times so it is best to only have to calculate it once
    int  N_size = Network.size() - 1;

//cout << "Network Size: " << N_size << endl;

    //Pushing back the result of the derivative of the cost funciton with respect to each final node
    for (int i = 0; i < Network[N_size].Node_list.size(); i++)
    {
        //Assigning the derivative of the cost function with respect to node i in the last layer to the Act_Func_Derivative
        Act_Func_Derivative = (Network[N_size].Node_list[i] - Correct_Output[i]);
//cout << "Act_Func_Derivative[" << i << "]: " << Act_Func_Derivative << endl;

        //if (Act_Func_Derivative < 0) { Act_Func_Derivative *= -1; }       Getting rid of absolute value because the negative sign determines the dirrection of the weight or bias

        //Adding derivative with respect to node i in the last layer to Back_Storage
        Back_Storage.push_back(Act_Func_Derivative);
    }

    //this variable is used to store already calculated values so that they don't need to be calculated more than once
    double already_calculated;

    //Main back propogation loop, goes through each layer backwards, does not include first layer as there are no biases or weights
    for (int layer = N_size; layer > 0; layer--)
    {
//cout << "Layer: " << layer << endl;
        //Updating Back_Storage for the next layer, this has to be done before weights are updated
        //updating the Back_Storage doesn't need to be done for the first layer so it is skipped
        if (layer != 1)
        {
//cout << "NF" << endl;

            for (int node = 0; node < Network[layer - 1].Node_list.size(); node++)
            {
//cout << "    Node: " << node << endl;
                temp_storage.push_back(0);

                for (int forward_node = 0; forward_node < Network[layer].Node_list.size(); forward_node++)
                {
                    temp_storage[node] += (D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[forward_node]) * Network[layer].Weight_list[forward_node][node] * Back_Storage[forward_node]);


//cout << "        forward_node: " << forward_node << endl;
                }
            }
        }

//cout << "Already Calculated" << endl;

        for (int node = 0; node < Network[layer].Node_list.size(); node++)
        {
//cout << "    Node: " << node << endl;

            already_calculated = Learning_Rate * D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[node]) * Back_Storage[node];

//cout << "        Already Calculated: " << already_calculated <<" D_Activation: " << D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[node]);
//cout << "        Back_Storage: " << Back_Storage[node] << endl;

            //Back propogation for each bias
//cout << "        Bias (before/after): " << Network[layer].Bias_list[node] << "        ";
            Network[layer].Bias_list[node] -= (already_calculated);
//cout << Network[layer].Bias_list[node] << endl;

//cout << "    Weights: " << endl;

            //Back propogation for each weight
            //Going through each node in the previous layer
            for (int previous_node = 0; previous_node < Network[layer - 1].Node_list.size(); previous_node++)
            {
//cout << "        previous node: " << previous_node << "        Weight (before/after): " << Network[layer].Weight_list[node][previous_node];
                Network[layer].Weight_list[node][previous_node] -= (already_calculated * Network[layer - 1].Node_list[previous_node]);
//cout << "        " << Network[layer].Weight_list[node][previous_node] << endl;
            }
        }

        //Swapping temp_storage with the Back_Storage
        if (layer != 1)
        {
//cout << "Clear and swap, END" << endl;
            //Setting the back_storage as the temp_storage then clearing the temp_storage
            Back_Storage.clear();
            Back_Storage = temp_storage;
            temp_storage.clear();
        }
    }

//cout << endl << endl;
}

// Forward propogating network
void Neural_Network::Forward_Propogate_SoftMax(vector<long double> Values)
{
    //Loading in values for the nodes of the first layer
    Network[0].Node_list = Values;
    Network[0].Node_list_UnActivated = Values;

    //Applying Activation for First set of nodes
    for (int i = 0; i < Network[0].Node_list.size(); i++)
    {
        Network[0].Node_list[i] = Activation_Function[Act_Func_Selection[0]](Network[0].Node_list[i]);
    }

    // Doing all the calculations for forward propogation, starts with second layer in matrix. The SoftMax for the last layer is done after this loop
    for (int i = 1; i < Network.size(); i++)
    {
        // going through each node in a layer
        for (int n = 0; n < Network[i].Node_list.size(); n++)
        {
            Network[i].Node_list[n] = 0;
            Network[i].Node_list_UnActivated[n] = 0;

            //summing together weight * node in the previous layer to get new node value
            for (int x = 0; x < Network[i - 1].Node_list.size(); x++)
            {
                Network[i].Node_list[n] += (Network[i - 1].Node_list[x] * Network[i].Weight_list[n][x]);
            }

            //Adding Bias
            Network[i].Node_list[n] += Network[i].Bias_list[n];

            //Assigning unactivated node to the Node_list_UnActivated variable
            Network[i].Node_list_UnActivated[n] = Network[i].Node_list[n];

            //Applying activation function to node
            Network[i].Node_list[n] = Activation_Function[Act_Func_Selection[i]](Network[i].Node_list[n]);
        }
    }

    //Resetting SoftMax_sum
    SoftMax_Sum = 0;

    //So I don't have to keep calculating where the last layer in the network is
    int last_layer_num = Network.size() - 1;

    //Calculating e^x values for Node_list_UnActivated
    for (int n = 0; n < Network[last_layer_num].Node_list.size(); n++)
    {
        //Setting all the unactivated nodes in the form e^x and adding that to the SoftMax_Sum which will be used in the back propagation
        Network[last_layer_num].Node_list_UnActivated[n] = pow(2.7182818285, Network[last_layer_num].Node_list_UnActivated[n]);
        SoftMax_Sum += Network[last_layer_num].Node_list_UnActivated[n];
    }

    //Setting the nodes by dividing the e^xi value by the sum of all e^x values;
    for (int n = 0; n < Network[last_layer_num].Node_list.size(); n++)
    {
        Network[last_layer_num].Node_list[n] = (Network[last_layer_num].Node_list_UnActivated[n] / SoftMax_Sum);
    }
}

//For Back Propogating the Network with SoftMax act func for last layer only
void Neural_Network::Back_Propogate_SoftMax(vector<double> Correct_Output)
{
    //The Back_Storage vector holds the information needed for each layer/step of back propogation
    //The temp_storage vector is used to update the Back_Storage Vector
    vector<long double> Back_Storage, temp_storage;

    //Used for setting up the Back_Storage with the cost functions
    long double Act_Func_Derivative;

    //I use this number a few times so it is best to only have to calculate it once
    int  N_size = Network.size() - 1;


    //Pushing back the result of the derivative of the cost funciton with respect to each final node
    for (int i = 0; i < Network[N_size].Node_list.size(); i++)
    {
        //Assigning the derivative of the cost function with respect to node i in the last layer to the Act_Func_Derivative
        Act_Func_Derivative = (Network[N_size].Node_list[i] - Correct_Output[i]);

        //if (Act_Func_Derivative < 0) { Act_Func_Derivative *= -1; }       Getting rid of absolute value because the negative sign determines the dirrection of the weight or bias

        //Adding derivative with respect to node i in the last layer to Back_Storage
        Back_Storage.push_back(Act_Func_Derivative);
    }

    //this variable is used to store already calculated values so that they don't need to be calculated more than once
    double already_calculated;

    //This is done so I don't have to keep calculating this value
    long double soft_max_squared = (SoftMax_Sum * SoftMax_Sum);
        
    //Main back propogation loop, goes through each layer backwards, does not include first layer as there are no biases or weights
    for (int layer = N_size; layer > 0; layer--)
    {
        //Updating Back_Storage for the next layer, this has to be done before weights are updated
        //updating the Back_Storage doesn't need to be done for the first layer so it is skipped
        if (layer != 1)
        {
            //For normal backprop without softmax
            if (layer != N_size)
            {
                for (int node = 0; node < Network[layer - 1].Node_list.size(); node++)
                {
                    temp_storage.push_back(0);

                    for (int forward_node = 0; forward_node < Network[layer].Node_list.size(); forward_node++)
                    {
                        temp_storage[node] += (D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[forward_node]) * Network[layer].Weight_list[forward_node][node] * Back_Storage[forward_node]);
                    }
                }
            }
            //For backprop with softmax
            else
            {
                for (int node = 0; node < Network[layer - 1].Node_list.size(); node++)
                {
                    temp_storage.push_back(0);

                    //The line indicates where the softmax function derivative part is applied
                    for (int forward_node = 0; forward_node < Network[layer].Node_list.size(); forward_node++)
                    {                         //-----------------------------------------------------------------------------------------------------------------------------------------//
                        temp_storage[node] += (((Network[layer].Node_list_UnActivated[forward_node] * (SoftMax_Sum - Network[layer].Node_list_UnActivated[forward_node]))/soft_max_squared) * Network[layer].Weight_list[forward_node][node] * Back_Storage[forward_node]);
                    }
                }
            }
        }

        for (int node = 0; node < Network[layer].Node_list.size(); node++)
        {
            already_calculated = Learning_Rate * D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[node]) * Back_Storage[node];

            //Back propogation for each bias
            Network[layer].Bias_list[node] -= (already_calculated);

            //Back propogation for each weight
            //Going through each node in the previous layer
            for (int previous_node = 0; previous_node < Network[layer - 1].Node_list.size(); previous_node++)
            {
                Network[layer].Weight_list[node][previous_node] -= (already_calculated * Network[layer - 1].Node_list[previous_node]);
            }
        }

        //Swapping temp_storage with the Back_Storage
        if (layer != 1)
        {
            //Setting the back_storage as the temp_storage then clearing the temp_storage
            Back_Storage.clear();
            Back_Storage = temp_storage;
            temp_storage.clear();
        }
    }
}

/*
* Discrete Package Start
*/

//Makes all weights and biases discrete
void Neural_Network::Discretify()
{
    //Going through whole network
    for (int n = 0; n < Network.size(); n++)
    {
        //Going through biases in layer
        for (int b = 0; b < Network[n].Bias_list.size(); b++) Network[n].Bias_list[b] = Discrete_Object_Network->Get_Closest_Value_Linear(Network[n].Bias_list[b]);
        
        //Going though weights in layer
        for (int w_y = 0; w_y < Network[n].Weight_list.size(); w_y++)
        {
            for (int w_x = 0; w_x < Network[n].Weight_list[w_y].size(); w_x++) Network[n].Weight_list[w_y][w_x] = Discrete_Object_Network->Get_Closest_Value_Linear(Network[n].Weight_list[w_y][w_x]);
        }
    }
}

//Forward propogating network normally but making all final values apart of a discrete list
void Neural_Network::Back_Propogate_Discrete(vector<double> Correct_Output)
{
    //The Back_Storage vector holds the information needed for each layer/step of back propogation
    //The temp_storage vector is used to update the Back_Storage Vector
    vector<long double> Back_Storage, temp_storage;

    //Used for setting up the Back_Storage with the cost functions
    long double Act_Func_Derivative;

    //I use this number a few times so it is best to only have to calculate it once
    int  N_size = Network.size() - 1;

        //Pushing back the result of the derivative of the cost funciton with respect to each final node
    for (int i = 0; i < Network[N_size].Node_list.size(); i++)
    {
        //Assigning the derivative of the cost function with respect to node i in the last layer to the Act_Func_Derivative
        Act_Func_Derivative = (Network[N_size].Node_list[i] - Correct_Output[i]);

        //Adding derivative with respect to node i in the last layer to Back_Storage
        Back_Storage.push_back(Act_Func_Derivative);
    }

    //this variable is used to store already calculated values so that they don't need to be calculated more than once
    double already_calculated;

    //Main back propogation loop, goes through each layer backwards, does not include first layer as there are no biases or weights
    for (int layer = N_size; layer > 0; layer--)
    {
        //Updating Back_Storage for the next layer, this has to be done before weights are updated
        //updating the Back_Storage doesn't need to be done for the first layer so it is skipped
        if (layer != 1)
        {
            for (int node = 0; node < Network[layer - 1].Node_list.size(); node++)
            {
                temp_storage.push_back(0);

                for (int forward_node = 0; forward_node < Network[layer].Node_list.size(); forward_node++)
                {
                    temp_storage[node] += (D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[forward_node]) * Network[layer].Weight_list[forward_node][node] * Back_Storage[forward_node]);
                }
            }
        }

        for (int node = 0; node < Network[layer].Node_list.size(); node++)
        {
            already_calculated = Learning_Rate * D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[node]) * Back_Storage[node];

            //Back propogation for each bias
            Network[layer].Bias_list[node] -= (already_calculated);

            //Discrete values
            Network[layer].Bias_list[node] = Discrete_Object_Network->Get_Closest_Value_Linear(Network[layer].Bias_list[node]);

            //Back propogation for each weight
            //Going through each node in the previous layer
            for (int previous_node = 0; previous_node < Network[layer - 1].Node_list.size(); previous_node++)
            {
                Network[layer].Weight_list[node][previous_node] -= (already_calculated * Network[layer - 1].Node_list[previous_node]);
                
                //Discrete values for weights
                Network[layer].Weight_list[node][previous_node] = Discrete_Object_Network->Get_Closest_Value_Linear(Network[layer].Weight_list[node][previous_node]);
            }
        }

        //Swapping temp_storage with the Back_Storage
        if (layer != 1)
        {
            //Setting the back_storage as the temp_storage then clearing the temp_storage
            Back_Storage.clear();
            Back_Storage = temp_storage;
            temp_storage.clear();
        }
    }
}

//Forward propogating network normally but making all final values apart of a discrete list
void Neural_Network::Back_Propogate_SoftMax_Discrete(vector<double> Correct_Output)
{
    //The Back_Storage vector holds the information needed for each layer/step of back propogation
    //The temp_storage vector is used to update the Back_Storage Vector
    vector<long double> Back_Storage, temp_storage;

    //Used for setting up the Back_Storage with the cost functions
    long double Act_Func_Derivative;

    //I use this number a few times so it is best to only have to calculate it once
    int  N_size = Network.size() - 1;


    //Pushing back the result of the derivative of the cost funciton with respect to each final node
    for (int i = 0; i < Network[N_size].Node_list.size(); i++)
    {
        //Assigning the derivative of the cost function with respect to node i in the last layer to the Act_Func_Derivative
        Act_Func_Derivative = (Network[N_size].Node_list[i] - Correct_Output[i]);

        //if (Act_Func_Derivative < 0) { Act_Func_Derivative *= -1; }       Getting rid of absolute value because the negative sign determines the dirrection of the weight or bias

        //Adding derivative with respect to node i in the last layer to Back_Storage
        Back_Storage.push_back(Act_Func_Derivative);
    }

    //this variable is used to store already calculated values so that they don't need to be calculated more than once
    double already_calculated;

    //This is done so I don't have to keep calculating this value
    long double soft_max_squared = (SoftMax_Sum * SoftMax_Sum);

    //Main back propogation loop, goes through each layer backwards, does not include first layer as there are no biases or weights
    for (int layer = N_size; layer > 0; layer--)
    {
        //Updating Back_Storage for the next layer, this has to be done before weights are updated
        //updating the Back_Storage doesn't need to be done for the first layer so it is skipped
        if (layer != 1)
        {
            //For normal backprop without softmax
            if (layer != N_size)
            {
                for (int node = 0; node < Network[layer - 1].Node_list.size(); node++)
                {
                    temp_storage.push_back(0);

                    for (int forward_node = 0; forward_node < Network[layer].Node_list.size(); forward_node++)
                    {
                        temp_storage[node] += (D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[forward_node]) * Network[layer].Weight_list[forward_node][node] * Back_Storage[forward_node]);
                    }
                }
            }
            //For backprop with softmax
            else
            {
                for (int node = 0; node < Network[layer - 1].Node_list.size(); node++)
                {
                    temp_storage.push_back(0);

                    //The line indicates where the softmax function derivative part is applied
                    for (int forward_node = 0; forward_node < Network[layer].Node_list.size(); forward_node++)
                    {                         //-----------------------------------------------------------------------------------------------------------------------------------------//
                        temp_storage[node] += (((Network[layer].Node_list_UnActivated[forward_node] * (SoftMax_Sum - Network[layer].Node_list_UnActivated[forward_node])) / soft_max_squared) * Network[layer].Weight_list[forward_node][node] * Back_Storage[forward_node]);
                    }
                }
            }
        }

        for (int node = 0; node < Network[layer].Node_list.size(); node++)
        {
            already_calculated = Learning_Rate * D_Activation_Function[Act_Func_Selection[layer]](Network[layer].Node_list_UnActivated[node]) * Back_Storage[node];

            //Back propogation for each bias
            Network[layer].Bias_list[node] -= (already_calculated);
            
            //Making Biases discrete
            Network[layer].Bias_list[node] = Discrete_Object_Network->Get_Closest_Value_Linear(Network[layer].Bias_list[node]);

            //Back propogation for each weight
            //Going through each node in the previous layer
            for (int previous_node = 0; previous_node < Network[layer - 1].Node_list.size(); previous_node++)
            {
                Network[layer].Weight_list[node][previous_node] -= (already_calculated * Network[layer - 1].Node_list[previous_node]);
                
                //Making biases discrete
                Network[layer].Weight_list[node][previous_node]  = Discrete_Object_Network->Get_Closest_Value_Linear(Network[layer].Weight_list[node][previous_node]);
            }
        }

        //Swapping temp_storage with the Back_Storage
        if (layer != 1)
        {
            //Setting the back_storage as the temp_storage then clearing the temp_storage
            Back_Storage.clear();
            Back_Storage = temp_storage;
            temp_storage.clear();
        }
    }
}
/*
* Discrete Package End
*/

//Function for calculating cost of network
double Neural_Network::Cost_Function(vector<double> Correct_Output)
{
    double cost = 0;
    int N_size = Network.size() - 1;

    for (int i = 0; i < Network[N_size].Node_list.size(); i++)
    {
        cost += 0.5 * pow((Network[N_size].Node_list[i] - Correct_Output[i]), 2);
        //   cout << "COST THINGY : " << cost << "  Final Node Value: " << Network[N_size].Node_list[i]  << "    Correct Output: " << Correct_Output[i] << endl;
    }

    return cost;
}

/*
You know that scene in indiana Jones when he finds the holy grail, this lost artifact that people thought was
gone forever. The code below is much like the holy grail except its not special and won't make you live forever
Both SAVE_Network_Binary and LOAD_Network_Binary were once a part of this code but have been lost to time. You
have not found the holy grail, you found garbage that doesn't work, maybe one day it will but that will be eons
from now

code below
*/
/*
void Neural_Network::SAVE_Network_Binary()
{
    //Creating out file in output mode for biases
    ofstream out_file_biases;

    //Opening out_file_biases
    out_file_biases.open("StoreBin_Biases.bin", ios::out | ios::binary);

    //Writing each bias vector to the BinBiases file, the first part of the write is a pointer to the bias being stored, the second part is the number of bytes required to store the value in the biase vector
    for (int i = 0; i < Network.size(); i++) { out_file_biases.write(reinterpret_cast<const char*>(&Network[i].Bias_list[0]), (Network[i].Bias_list.size() * sizeof(Network[i].Bias_list[0]))); }

    out_file_biases.close();


    //Creating out file in output mode for weights
    ofstream out_file_weights;

    //Opening out_file_weights
    out_file_weights.open("StoreBin_Weights.out", ios::out | ios::binary);

    //Writing each vector in each 2D vector of the weights for all the weights in the network
    for (int i = 0; i < Network.size(); i++)
    {
        //writing each weight vector in each layer of the network
        for (int x = 0; x < Network[i].Weight_list.size(); x++)
        {
            out_file_weights.write(reinterpret_cast<const char*>(&Network[i].Weight_list[x][0]), (Network[i].Weight_list[x].size() * sizeof(Network[i].Weight_list[x][0])));
        }
    }

    out_file_weights.close();
}
void Neural_Network::LOAD_Network_Binary()
{
    //Creating file in input/read mode for biases
    ifstream in_file_biases;

    //Opening in_file_biases
    in_file_biases.open("StoreBin_Biases.out", ios::in | ios::binary);

    //creating and intializing byte size data for each vector
    vector<size_t> bias_bytes_input(Network.size());

    //Reading each chunk out of the file, the first part is the pointer to the bias vector, the second part is the size of the datatype in the vector
    int network_counter = 0;
    while (in_file_biases.read(reinterpret_cast<char*>(&Network[network_counter].Bias_list[0]), (Network[network_counter].Bias_list.size() * sizeof(Network[network_counter].Bias_list[0]))))
    {
        for (int i = 0; i < Network[network_counter].Bias_list.size(); i++)
        {
            cout << Network[network_counter].Bias_list[i] << " ";
        }
        cout << endl;
        network_counter++;
    }

    in_file_biases.close();


    //Creating file in input/read mode for weights
    ifstream in_file_weights;

    //Opening in_file_weights
    in_file_weights.open("StoreBin_Weights.out", ios::in | ios::binary);

    //Creating byte size data for each weight vector (this will just be a 1D vector of all the weight vector sizes put together, I just found it easier this way)
    vector<size_t> weights_bytes_input;

    //Reading each chunk of weight vector form memory and storing it in the right place
    network_counter = 0;
    int weight_counter = 0;

    while (in_file_weights.read(reinterpret_cast<char*>(&Network[network_counter].Weight_list[weight_counter][0]), (Network[network_counter].Weight_list[weight_counter].size() * sizeof(Network[network_counter].Weight_list[weight_counter][0]))))
    {
        //incrementing the weight counter to see what the next weight counter value would be
        weight_counter++;

        //if all the weight vectors in the network layer have been loaded, reset the weight counter and increment the network counter
        if (weight_counter >= Network[network_counter].Weight_list.size())
        {
            cout << "WL: " << Network[network_counter].Weight_list.size() << "  W: " << weight_counter << "  N: " << network_counter << endl;

            weight_counter = 0;
            network_counter++;
        }
    }

    in_file_weights.close();

}
*/

//Save binary data from .ppm image
void Neural_Network::SAVE_Network_Binary()
{
    /*
    Calculating how many double are needed to desribe the network
    */

    //Adding number of layers
    int size = 1;

    //Adding number of nodes and act funcs
    size += (2 * Network.size());

    //Adding the number of biases (no biases in first layer)
    for (int i = 1; i < Network.size(); i++) size += Network[i].Bias_list.size();

    //Adding number of weights (by multiplying the layer together)
    for (int i = 0; i < Network.size() - 1; i++) size += (Network[i].Node_list.size() * Network[i + 1].Node_list.size());


    /*
    Opening and storing data in image
    */

    //opening .ppm file to write binary data
    ofstream image;
    image.open("image.ppm");

    int pixles_needed = ceil((size * 2.666666666));
    int dimentions = ceil(sqrt(pixles_needed));

    //So I know when to move to the next pixel
    int info_added = 0;

    if (image.is_open())
    {
        //place header information
        image << "P3" << endl;
        image << dimentions << " " << dimentions << endl;
        image << "255" << endl;


        //Initial information for network

        //Layer information
        double info = Network.size();
        doubleToBytes(info);

        //Saving Byte information
        for (int i = 0; i < sizeof(double); i++)
        {
            image << byteData[i];

            //For keeping pixles of fixed length
            if ((info_added % 3 == 0) || (info_added % 3 == 1)) image << " ";
            if (info_added % 3 == 2) image << endl;
            info_added++;
        }

        //Node information
        for (int i = 0; i < Network.size(); i++)
        {
            info = Network[i].Node_list.size();
            doubleToBytes(info);

            //Saving Byte information
            for (int i = 0; i < sizeof(double); i++)
            {
                image << byteData[i];

                //For keeping pixles of fixed length
                if ((info_added % 3 == 0) || (info_added % 3 == 1)) image << " ";
                if (info_added % 3 == 2) image << endl;
                info_added++;
            }
        }

        //Act Func information
        for (int i = 0; i < Network.size(); i++)
        {
            info = Act_Func_Selection[i];
            doubleToBytes(info);

            //Saving Byte information
            for (int i = 0; i < sizeof(double); i++)
            {
                image << byteData[i];

                //For keeping pixles of fixed length
                if ((info_added % 3 == 0) || (info_added % 3 == 1)) image << " ";
                if (info_added % 3 == 2) image << endl;
                info_added++;
            }
        }

        //Bias information
        for (int i = 1; i < Network.size(); i++)
        {
            for (int x = 0; x < Network[i].Bias_list.size(); x++)
            {
                info = Network[i].Bias_list[x];
                doubleToBytes(info);

                //Saving Byte information
                for (int i = 0; i < sizeof(double); i++)
                {
                    image << byteData[i];

                    //For keeping pixles of fixed length
                    if ((info_added % 3 == 0) || (info_added % 3 == 1)) image << " ";
                    if (info_added % 3 == 2) image << endl;
                    info_added++;
                }
            }
        }

        //Weight information
        for (int i = 1; i < Network.size(); i++)
        {
            for (int y = 0; y < Network[i].Weight_list.size(); y++)
            {
                for (int x = 0; x < Network[i].Weight_list[y].size(); x++)
                {
                    info = Network[i].Weight_list[y][x];
                    doubleToBytes(info);

                    //Saving Byte information
                    for (int i = 0; i < sizeof(double); i++)
                    {
                        image << byteData[i];

                        //For keeping pixles of fixed length
                        if ((info_added % 3 == 0) || (info_added % 3 == 1)) image << " ";
                        if (info_added % 3 == 2) image << endl;
                        info_added++;
                    }
                }
            }
        }

        //Adding null pixles to complete image
        while (((dimentions * dimentions) - (info_added / 2.66666)) > 0)
        {
            image << 0;

            //For keeping pixles of fixed length
            if ((info_added % 3 == 0) || (info_added % 3 == 1)) image << " ";
            if (info_added % 3 == 2) image << endl;
            info_added++;
        }
    }
    image.close();
}

//Load binary data from .ppm image
void Neural_Network::LOAD_Network_Binary(bool create_network)
{
    cout << "Load Network" << endl;
    ifstream image("image.ppm", std::ios::binary);

    string format;
    double dimensions, max_value;

    double network_length;
    vector<double> network_nodes_per_layer;
    vector<double> act_func_per_layer;

    if (image.is_open())
    {
        // Read the header
        image >> format;
        if (format != "P3") Error("Image is not in P3 Format");

        image >> dimensions;
        image >> dimensions;
        image >> max_value;

        //Getting Length of network
        for (int i = 0; i < 8; i++) image >> byteData[i];
        network_length = bytesToDouble();

        //Getting size of each node per layer
        for (int i = 0; i < network_length; i++)
        {
            for (int i = 0; i < 8; i++) image >> byteData[i];
            network_nodes_per_layer.push_back(bytesToDouble());
        }

        //Getting activation function per layer
        for (int i = 0; i < network_length; i++)
        {
            for (int i = 0; i < 8; i++) image >> byteData[i];
            act_func_per_layer.push_back(bytesToDouble());
        }

        //If the network is being created
        if (create_network && Start_accessed)
        {
            //Adding n layers (from image) with 1 node each and act func 0
            for (int i = 0; i < network_length; i++) ADD_Layer(network_nodes_per_layer[i], act_func_per_layer[i]);
        }
        else if (create_network && !Start_accessed) Error("Cannot initialize network from image with a network already initialized");
        else if (!create_network && Start_accessed) Error("The network has not been created and no new network is desired, impossible");
        else if (!create_network && !Start_accessed)
        {
            if (network_length != Network.size()) Error("Image Network Length does not match current network");
            for (int i = 0; i < network_length; i++)
            {
                if (network_nodes_per_layer[i] != Network[i].Node_list.size()) Error("Image Nodes per layer does not match with current network");
                if (act_func_per_layer[i] != Act_Func_Selection[i]) Error("Image Act Funcs do not match with current network");
            }
        }

        //Setting biases
        for (int i = 0; i < Network.size(); i++)
        {
            for (int y = 0; y < Network[i].Bias_list.size(); y++)
            {
                for (int x = 0; x < 8; x++) image >> byteData[x];
                Network[i].Bias_list[y] = bytesToDouble();
            }
        }

        //Setting Weights
        for (int i = 0; i < Network.size(); i++)
        {
            for (int y = 0; y < Network[i].Weight_list.size(); y++)
            {
                for (int x = 0; x < Network[i].Weight_list[y].size(); x++)
                {
                    for (int u = 0; u < 8; u++) image >> byteData[u];
                    Network[i].Weight_list[y][x] = bytesToDouble();
                }
            }
        }
    }
    image.close();
}

//For clearing both FILE_Store_Biases and FILE_Store_Weights
void Neural_Network::ERASE_Files()
{
    ofstream biase_file_delete;
    biase_file_delete.open(FILE_Store_Biases, ofstream::out | ofstream::trunc);
    biase_file_delete.close();

    ofstream weights_file_delete;
    weights_file_delete.open(FILE_Store_Weights, ofstream::out | ofstream::trunc);
    weights_file_delete.close();
}

// Saving all Bias and Weight values to two different files so they can be used later
void Neural_Network::SAVE_Network_Text(bool Empty_files)
{
    if (Empty_files) ERASE_Files();

    // For Saving Bias Values
    ofstream Biases_File(FILE_Store_Biases);

    // Saving each Bias value where each line is a layer and each value is seperated by a space
    // The first layer does not have any biases so it is skipped
    for (int i = 1; i < Network.size(); i++)
    {
        for (int x = 0; x < Network[i].Bias_list.size(); x++) { Biases_File << Network[i].Bias_list[x] << " "; }
        Biases_File << endl;
    }
    Biases_File.close();


    // For Saving Weight Values
    ofstream Weights_File(FILE_Store_Weights);

    // Saving each group of weights per layer on one line and seperating each row by a '|'
    // The first layer does not have any weights so it is skipped
    for (int i = 1; i < Network.size(); i++)
    {
        for (int y = 0; y < Network[i].Weight_list.size(); y++)
        {
            for (int x = 0; x < Network[i].Weight_list[y].size(); x++)
            {
                Weights_File << Network[i].Weight_list[y][x];

                if (x != Network[i].Weight_list[y].size() - 1)
                {
                    Weights_File << " ";
                }
            }
            Weights_File << "|";
        }
        Weights_File << endl;
    }
    Weights_File.close();
}

//Saving all final node values (primarily for debugging)
void Neural_Network::SAVE_Nodes_Text()
{
    ofstream Nodes_file(FILE_Store_Nodes);

    for (int x = 0; x < Network[Network.size() - 1].Node_list.size(); x++) { Nodes_file << Network[Network.size() - 1].Node_list[x] << " "; }
    Nodes_file << endl;

    Nodes_file.close();
}

//For clearing all VIS files
void Neural_Network::ERASE_VIS_Files()
{
    ofstream biase_file_delete;
    biase_file_delete.open(FILE_VIS_Store_Bias, ofstream::out | ofstream::trunc);
    biase_file_delete.close();

    ofstream weights_file_delete;
    weights_file_delete.open(FILE_VIS_Store_Weights, ofstream::out | ofstream::trunc);
    weights_file_delete.close();

    ofstream actfunc_file_delete;
    actfunc_file_delete.open(FILE_VIS_Store_ActFunc, ofstream::out | ofstream::trunc);
    actfunc_file_delete.close();

    ofstream layer_layout_file_delete;
    layer_layout_file_delete.open(FILE_VIS_Store_Node_Layout, ofstream::out | ofstream::trunc);
    layer_layout_file_delete.close();
}

//Saves network bias and weight data in a formate Joel's code can read
//A lot of things can be better optimized in this function but I have better things to do in this network
void Neural_Network::SAVE_Network_Text_VIS(bool Empty_files)
{
    //Erasing files then closing them, (ROWAN FIX!) you can do this below this if statement once the file is open, not sure if works though
    if (Empty_files)
    {
        ERASE_VIS_Files();
    }

    string end_character = ",";

    // For Saving Bias Values
    ofstream Biases_File(FILE_VIS_Store_Bias);

    // Saving each Bias value where each line is a layer and each value is seperated by end_character
    // The first layer does not have any biases so it is skipped
    for (int i = 0; i < Network.size(); i++)
    {
        for (int x = 0; x < Network[i].Bias_list.size(); x++)
        {
            Biases_File << Network[i].Bias_list[x];

            if (x != Network[i].Bias_list.size() - 1) { Biases_File << end_character; }
        }

        if (i != Network.size() - 1) { Biases_File << endl; }
    }
    Biases_File.close();


    // For Saving Weight Values
    ofstream Weights_File(FILE_VIS_Store_Weights);

    int end_of_line = 0;

    //Making first line in file blank
    Weights_File << endl;

    // Saving each group of weights per layer on one line and seperating each row by a '|'
    // The first layer does not have any weights so it is skipped
    for (int i = 1; i < Network.size(); i++)
    {
        for (int y = 0; y < Network[i - 1].Node_list.size(); y++)
        {
            for (int x = 0; x < Network[i].Node_list.size(); x++)
            {
                Weights_File << Network[i].Weight_list[x][y];
                Weights_File << end_character; //Ideally there is not a comma at the end of each line in the weight file but I can't get the logic to work so Joel has to deal with this now
            }
        }

        if (i != Network.size() - 1) { Weights_File << endl; }
    }
    Weights_File.close();


    //For Saving Activation Function Data
    ofstream ActFunc_File(FILE_VIS_Store_ActFunc);

    for (int i = 0; i < Network.size(); i++)
    {
        for (int x = 0; x < Network[i].Node_list.size(); x++)
        {
            ActFunc_File << Act_Func_Selection[i];

            if (x != Network[i].Node_list.size() - 1) { ActFunc_File << end_character; }
        }

        if (i != Network.size() - 1) { ActFunc_File << endl; }
    }
    ActFunc_File.close();


    //For Saving Layer Layout data
    ofstream Layer_Layout(FILE_VIS_Store_Node_Layout);

    for (int i = 0; i < Network.size(); i++)
    {
        Layer_Layout << Network[i].Node_list.size();

        if (i != Network.size() - 1) { Layer_Layout << endl; }
    }

    Layer_Layout.close();
}

//Loading in all the weights and biases from the two storage text files (FILE_Store_Biases, and FILE_Store_Weights)
void Neural_Network::LOAD_Network_Text()
{
    // Opening Biases File
    ifstream Biases_File(FILE_Store_Biases);

    // Vars used
    string line;
    int line_count = 1; //1 because first layer doesn have any biases
    int Bias_count = 0;

    string number_holder = "";

    // Going through each line and extracting the bias data
    while (getline(Biases_File, line))
    {
        // Going through each character in the file and assigning it to the corresponding spot in the network
        for (int i = 0; i < line.length(); i++)
        {
            if (isdigit(line[i]) || line[i] == '-' || line[i] == '.' || line[i] == 'e') { number_holder += line[i]; }

            // making sure the previous char was not a space so this isn't done twice
            // and making sure the number_holder isn't empty
            else if (!isspace(line[i - 1]) && number_holder != "")
            {
                // Turing the string number_holder to a double then assigning it to a bias value
                Network[line_count].Bias_list[Bias_count] = stod(number_holder);

                Bias_count++;
                number_holder = "";
            }
        }
        Bias_count = 0;
        line_count++;
    }
    Biases_File.close();



    // Opening Weight File
    ifstream Weights_File(FILE_Store_Weights);

    // Vars used  
    number_holder = "";
    line_count = 1; //1 because first layer doesn have any weights
    int Weight_rows = 0, Weight_columbs = 0;

    // Going through each line and extracting the weight data
    while (getline(Weights_File, line))
    {
        // Going through each character in the file and assigning it to the corresponding spot in the network
        for (int i = 0; i < line.length(); i++)
        {
            if (isdigit(line[i]) || line[i] == '-' || line[i] == '.' || line[i] == 'e') { number_holder += line[i]; }

            // Checking to see if it's a start of a new row
            else if (line[i] == '|' && number_holder != "")
            {
                // Turing the string number_holder to a double then assigning it to a bias value
                Network[line_count].Weight_list[Weight_rows][Weight_columbs] = stod(number_holder);

                number_holder = "";

                Weight_columbs = 0;
                Weight_rows++;
            }

            // making sure the previous char was not a space so this isn't done twice
            // and making sure the number_holder isn't empty
            else if (!isspace(line[i - 1]) && number_holder != "")
            {
                // Turing the string number_holder to a double then assigning it to a bias value
                Network[line_count].Weight_list[Weight_rows][Weight_columbs] = stod(number_holder);

                number_holder = "";
                Weight_columbs++;
            }
        }

        Weight_rows = 0;
        Weight_columbs = 0;
        line_count++;
    }

    Weights_File.close();
}

//Safety Function
void Neural_Network::SAFETY_Run()
{
    bool Exit = false;

    if (Rand_Low_Range > Rand_High_Range)
    {
        cout << "ERROR: Low range greater than high range" << endl;
        Exit = true;
    }
    else if (Rand_Low_Range == Rand_High_Range)
    {
        cout << "ERROR: Low range equals high range" << endl;
        Exit = true;
    }

    if (Rand_Decimal_Multiplier <= 0)
    {
        cout << "ERROR: Rand_Decimal_Multiplier value is not allowed" << endl;
        Exit = true;
    }
    else if (Rand_Decimal_Multiplier >= 10000)
    {
        cout << "WARNING: Rand_Decimal_Multiplier is high" << endl;
    }

    if (Learning_Rate <= 0)
    {
        cout << "ERROR: Learning_Rate value is not allowed" << endl;
        Exit = true;
    }
    else if (Learning_Rate > 1)
    {
        cout << "WARNING: Learning_Rate value is high" << endl;
    }

    if (Act_Func_Selection.size() != Network.size())
    {
        cout << "ERROR: Activation_Function size does not match Network size" << endl;
        cout << "Activation Function Size: " << Act_Func_Selection.size() << "  |  Network Size: " << Network.size() << endl;
        Exit = true;
    }

    if (FILE_Store_Biases == "") { cout << "WARNING: FILE_Store_Biases file empty" << endl; }
    else if (FILE_Store_Nodes == "") { cout << "WARNING: FILE_Store_Nodes file empty" << endl; }
    else if (FILE_Store_Weights == "") { cout << "WARNING: FILE_Store_Weights file empty" << endl; }
    else if (FILE_VIS_Store_Weights == "") { cout << "WARNING: FILE_VIS_Store_Weights file empty" << endl; }
    else if (FILE_VIS_Store_Bias == "") { cout << "WARNING: FILE_VIS_Store_Bias file empty" << endl; }
    else if (FILE_VIS_Store_ActFunc == "") { cout << "WARNING: FILE_VIS_Store_ActFunc file empty" << endl; }
    else if (FILE_VIS_Store_Node_Layout == "") { cout << "WARNING: FILE_VIS_Store_Node_Layout file empty" << endl; }

    cout << "Safety Check Done!" << endl;

    if (Exit) { exit(0); }
}

// Printing the contrsuction of the network, how many nodes amd layers as wel as the weight matrix side
void Neural_Network::Print_Network_Construction()
{
    cout << "Number of Layers: " << Network.size() << endl;
    cout << "Activation Function List: ";
    for (int i = 0; i < Network.size(); i++)
    {
        cout << Act_Func_Selection[i];

        if (i != Network.size() - 1) cout << ", ";
    }
    cout << endl;

    // printing how many nodes is in each layer
    for (int i = 0; i < Network.size(); i++)
    {
        cout << "Layer: " << i << "     Nodes: " << Network[i].Node_list.size();

        // First Layer does no have weights
        if (i != 0)
        {
            cout << "     Weight Matrix  |  Length: " << Network[i].Weight_list[0].size();
            cout << "     Columns: " << Network[i].Weight_list.size();
        }
        cout << endl;
    }

    cout << endl;
}

// Printing the final values for each final node
void Neural_Network::Print_Final_Nodes()
{
    cout << "Layer: " << Network.size() - 1 << endl;

    // Printing out each node number and the corresponding value
    for (int i = 0; i < Network[Network.size() - 1].Node_list.size(); i++)
    {
        cout << "Node: " << i << "     Value: " << Network[Network.size() - 1].Node_list[i] << endl;
    }

    cout << endl;
}

//Printing whole network for debugging
void Neural_Network::Print_Whole_Network()
{
    cout << "Network Layout" << endl;

    for (int i = 0; i < Network.size(); i++)
    {
        cout << "Layer: " << i << endl;
        cout << "Act Func: " << Act_Func_Selection[i] << endl;

        for (int y = 0; y < Network[i].Node_list.size(); y++)
        {
            cout << "   Node:     " << Network[i].Node_list[y] << endl;

            if (i != 0)
            {
                cout << "   Bias:     " << Network[i].Bias_list[y] << endl;
                cout << "   Weights:  " << endl;

                for (int x = 0; x < Network[i].Weight_list[y].size(); x++)
                {
                    cout << "      W[" << x << "]: " << Network[i].Weight_list[y][x] << endl;
                }
            }
        }
    }
}