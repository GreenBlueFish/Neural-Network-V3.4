#ifndef RUNFUNCTIONS_H
#define RUNFUNCTIONS_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <cstring>
#include <sstream>

//Including header file which has all the functions in the neural network class in it
#include "Network.h"

//Including header file which has all the functions to train the neural network
#include "Training.h"

//Including header file which has all the functions to generate permutations for mass network creation
#include "Permutations.h"

//Including header file which has all the functions for creating a map for classification testing and training
#include "Map.h"

//Including header file which has all the functions for creating a discrete network
#include "DiscreteValues.h"

using namespace std;

class RunFunctions 
{
private:

public:
    //For Running Permutations on network
    struct Network_Data
    {
        double All_Weight_Initial = 0.5, All_Bias_Initial = 1;

        bool Rand_On = true;
        double Low_Range = -1, High_Range = 1, Decimal_Multiplier = 1000;

        double Learning_Rate = 0.001;

        vector<int> Layer_Layout;
        vector<int> Act_Func_Layout;
        vector<vector<int>> permutations = {};
        vector<int> Standard_Permutation_Unit; //For Network_Generation Function

        bool Load_Weight_Bias_Data = false;
        bool Save_Weight_Bias_Data = false, erase_files = false;

        string Store_Weights_File = "StoreWeights.txt", Store_Bias_File = "StoreBiases.txt";

        bool Load_Weight_Bias_Data_Bin = false;
        bool Save_Weight_Bias_Data_Bin = false;

        string Store_Weight_Bias_File_Bin = "image.ppm";
        string Plotting_Weight_Bias_File = "Plotting_Data.txt";

        bool Load_Training_Data = false;
        bool Load_Testing_Data = false;

        string Training_Input_File = "Training_Input.txt", Training_Output_File = "Learning_Correct_Output.txt";
        string Testing_Input_File = "Testing_Input.txt", Testing_Output_File = "Testing_Correct_Output.txt";

        bool Create_Training_Data = false, Add_on_Training_Data = false;
        int Create_Training_Data_Size = 100;

        bool Create_Testing_Data = false, Add_on_Testing_Data = false;
        int Create_Testing_Data_Size = 50;

        double Data_Creation_Low_Range = -1, Data_Creation_High_Range = 1, Data_Creation_Decimal_Multiplier = 1000;

        bool Use_Standard_Epoch = false;

        int Epoch_Shuffles = 0;
        int Runs_Through_Epoch = 4;

        int Max_Generation_Runs = 0; //For Network_Generation Function
    };
    void Network_Permutator();

    //For Generating Network Runs
    struct Trial_Holder                 //Holds information on the network and what cost it created
    {
        double average_cost;
        vector<int> Node_Layout;
        vector<int> ActFunc_Layout;
    };
    void Network_Generator_Text();
    void Network_Generator();

    //For doing standard one run forward and back propogations
    void Standard_Run();

    string plot_file = "Plotting_Data.txt";
    void Plot_Network(double low_point, double high_point, double number_of_points);

    //For creating data and passing through run functions
    Network_Data Run_Data;

    //Discrete object
    Discrete* Discrete_Object_RunFunctions = nullptr;

    void Run_Map(bool use_discrete);
};

#endif