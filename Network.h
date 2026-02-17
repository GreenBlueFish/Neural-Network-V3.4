#ifndef NETWORK_H
#define NETWORK_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <cstring>
#include <sstream>

#include "DiscreteValues.h"

using namespace std;

//Activation functions and their derivatives
double Null(double Input);
double DERIVATIVE_Null(double Input);

double Sigmoid(double Input);
double DERIVATIVE_Sigmoid(double Input);

double TanH(double Input);
double DERIVATIVE_TanH(double Input);

double ReLU(double Input);
double DERIVATIVE_ReLU(double Input);

double Leaky_ReLU(double Input);
double DERIVATIVE_Leaky_ReLU(double Input);

double Sine(double Input);
double DERIVATIVE_Sine(double Input);

double Cosine(double Input);
double DERIVATIVE_Cosine(double Input);

class Neural_Network
{
private:
    // Holds the nodes, biases, and weights in each layer of the network
    //The Node_list_UnActivated holds all the node values without any activation function applied to it
    struct LAYER
    {
        vector<long double> Node_list;
        vector<long double> Node_list_UnActivated;
        vector<double> Bias_list;
        vector<vector<double>> Weight_list;
    };

    // This bool will prevent users from creating two starts
    bool Start_accessed = true;

    //For vector of activation function
    typedef double func(double);
    typedef func* pfunc;
    typedef vector<pfunc> ActFuncVect;
    ActFuncVect Activation_Function;        //Holds all pointers to activation function functions
    ActFuncVect D_Activation_Function;      //Holds all pointers to derived activation fuinction functions

    //For saving network and reading to it from .ppm file
    vector<int> byteData;
    unsigned char byteArray[sizeof(double)]; //this is here so I don't delclare it every time I run doubletoBytes which will be alot

    void doubleToBytes(double value);
    double bytesToDouble();

public:
    //Function to print an error to the terminal
    void Error(string error);

    //Vector holding the whole network
    vector<LAYER> Network;

    //This vector is for selecting which layer will use which activation function
    vector<int> Act_Func_Selection;

    //Constructor for initial start up sequence
    Neural_Network();

    //Option of selecting the random number on and off
    bool Rand_On = false;

    //For range of random numbers as well as a multiplier which turns a random number into a decimal value
    double Rand_Low_Range = -1, Rand_High_Range = 1, Rand_Decimal_Multiplier = 1;

    //Allows user to set default weights and biases if they do not want random number (Rand_On = false)
    double No_Rand_Default_Value_Weights = 0.5;
    double No_Rand_Default_Value_Biases = 1;

    //For generating random numbers for weights and biases
    double random_generator();

    //Adding A layer to the network, for the first layer only nodes are added, for all other layers connecting weights and biases are added
    void ADD_Layer(int number_of_nodes, int activation_function);

    //Overloading ADD_Layer function
    //Adding A layer to the network in any place except at the end and at the beginniner of the network
    void ADD_Layer(int number_of_nodes, int activation_function, int position);

    //Deletes a layer than patches up the weight vectors between the two layers attach to the layer deleted
    void DELETE_Layer(int position);

    //Resets all the networks weight and bias data either random or not random
    void RESET_Values();

    //Adds n nodes to a layer in the network
    void ADD_Node(int position_in_network, int number_of_nodes);

    //Deletes n nodes from a layer of the network
    void DELETE_Node(int position_in_network, int number_of_nodes);

    //double for learning rate
    double Learning_Rate = 0.0001;

    //Forward propogating network
    void Forward_Propogate(vector<long double> Values);

    //For Back Propogating the Network
    void Back_Propogate(vector<double> Correct_Output);

    //Holds the sum of all e^xi's so I don't have to keep calculating for back propogation
    long double SoftMax_Sum = 0;

    //Forward propogating network using SoftMax as final last layer value
    void Forward_Propogate_SoftMax(vector<long double> Values);

    //For Back Propogating the Network with SoftMax act func for last layer only
    void Back_Propogate_SoftMax(vector<double> Correct_Output);

    /*
    * Discrete Package Start
    */

    //Discrete object
    Discrete* Discrete_Object_Network = nullptr;

    //Makes all weights and biases discrete
    void Discretify();

    //Forward propogating network normally but making all final values apart of a discrete list
    void Back_Propogate_Discrete(vector<double> Correct_Output);

    //Forward propogating network normally but making all final values apart of a discrete list
    void Back_Propogate_SoftMax_Discrete(vector<double> Correct_Output);

    /*
    * Discrete Package End
    */

    //Function for calculating cost of network
    double Cost_Function(vector<double> Correct_Output);

    //File Settings so the user can change where everything is stored and loaded from
    string FILE_Store_Biases = "StoreBiases.txt";
    string FILE_Store_Nodes = "StoreNodes.txt";
    string FILE_Store_Weights = "StoreWeights.txt";

    string FILE_VIS_Store_Weights = "File_Vis_Weights.txt";
    string FILE_VIS_Store_Bias = "File_Vis_Biases.txt";
    string FILE_VIS_Store_ActFunc = "File_Vis_ActFuncs.txt";
    string FILE_VIS_Store_Node_Layout = "File_Vis_NodeLayout.txt";

    //Save binary data from .ppm image
    void SAVE_Network_Binary();

    //Load binary data from .ppm image
    void LOAD_Network_Binary(bool create_network);

    //For clearing both StoreNodes.txt and Store Weights.txt
    void ERASE_Files();

    //Saving all Bias and Weight values to two different files so they can be used later
    void SAVE_Network_Text(bool Empty_files);

    //Saving Final Node Values
    void SAVE_Nodes_Text();

    //For clearing all VIS files
    void ERASE_VIS_Files();

    //Saves network bias and weight data in a formate Joel's code can read
    void SAVE_Network_Text_VIS(bool Empty_file);

    //Loading in all the weights and biases from the two storage text files (FILE_Store_Biases, and FILE_Store_Weights)
    void LOAD_Network_Text();

    //Safety Function
    void SAFETY_Run();

    //Printing the contrsuction of the network, how many nodes amd layers as wel as the weight matrix side
    void Print_Network_Construction();

    // Printing the final values for each final node
    void Print_Final_Nodes();

    //Printing whole network for debugging
    void Print_Whole_Network();
};

#endif