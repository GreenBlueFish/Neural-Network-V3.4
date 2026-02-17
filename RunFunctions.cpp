#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <sstream>

#include "RunFunctions.h"

//Including header file which has all the functions in the neural network class in it
#include "Network.h"

//Including header file which has all the functions to train the neural network
#include "Training.h"

//Including header file which has all the functions to generate permutations for mass network creation
#include "Permutations.h"

//Includung header file which has all the functions for creating a map for classification testing and training
#include "Map.h"

using namespace std;

void RunFunctions::Network_Permutator()
{
    //Creating Network
    Neural_Network N1;

    N1.No_Rand_Default_Value_Weights = Run_Data.All_Weight_Initial;
    N1.No_Rand_Default_Value_Biases = Run_Data.All_Bias_Initial;

    N1.Rand_On = Run_Data.Rand_On;
    N1.Rand_High_Range = Run_Data.High_Range;
    N1.Rand_Low_Range = Run_Data.Low_Range;
    N1.Rand_Decimal_Multiplier = Run_Data.Decimal_Multiplier;

    N1.Learning_Rate = Run_Data.Learning_Rate;

    for (int i = 0; i < Run_Data.Layer_Layout.size(); i++)
    {
        N1.ADD_Layer(Run_Data.Layer_Layout[i], 0);
    }

    N1.FILE_Store_Weights = Run_Data.Store_Weights_File;
    N1.FILE_Store_Biases = Run_Data.Store_Bias_File;

    N1.SAVE_Network_Text(true);


    //Grabbing Data
    Data D1;

    D1.First_Layer_Size = Run_Data.Layer_Layout[0];
    D1.Last_Layer_Size = Run_Data.Layer_Layout[Run_Data.Layer_Layout.size() - 1];

    D1.GRAB_Training_Data(Run_Data.Training_Input_File, Run_Data.Training_Output_File);
    D1.GRAB_Testing_Data(Run_Data.Testing_Input_File, Run_Data.Testing_Output_File);

    //These two vectors hold all of the input and output training data
    vector<vector<long double>> Input_Training_Data;
    vector<vector<double>> Output_Training_Data;

    Input_Training_Data = D1.Input_Training_Data;
    Output_Training_Data = D1.Output_Training_Data;


    //These two vectors hold all of the input and output testing data
    vector<vector<long double>> Input_Testing_Data;
    vector<vector<double>> Output_Testing_Data;

    Input_Testing_Data = D1.Input_Testing_Data;
    Output_Testing_Data = D1.Output_Testing_Data;

    //Grabbing Permutations
    Permutations P1;

    //Holds all desired Permutations
    vector<vector<int>> permutations = Run_Data.permutations;

    //Running Permutation Algortihm
    P1.Permutation_Generator(permutations, false);

    //Used for calculating cost of each run
    long double cost_sum = 0;

    double cost_value = 0;

    //For holding highest cost and what permutation lead to that cost
    vector<int> High_Cost_Permutation;
    double high_cost = 0;

    //For holding lowest cost and what permutation lead to that cost
    vector<int> Low_Cost_Permutation;
    double low_cost = 10000;        //Extremely high cost function so that a lower one can be updated

    for (int Permutation_run = 0; Permutation_run < P1.Total_Permutations.size(); Permutation_run++)
    {
        //Loading Network
        N1.LOAD_Network_Text();

        //Resseting Order of Training and Testing Data
        Input_Training_Data.clear();
        Input_Training_Data = D1.Input_Training_Data;
        Output_Training_Data.clear();
        Output_Training_Data = D1.Output_Training_Data;

        Input_Testing_Data.clear();
        Input_Testing_Data = D1.Input_Testing_Data;
        Output_Testing_Data.clear();
        Output_Testing_Data = D1.Output_Testing_Data;

        //Setting up Activation Functions Per Layer based on Permutations
        N1.Act_Func_Selection.clear();
        N1.Act_Func_Selection = P1.Total_Permutations[Permutation_run];

        //Main Learning Loop
        for (int x = 0; x < Run_Data.Runs_Through_Epoch; x++)
        {
            D1.RANDOMIZE_Epoch(Run_Data.Epoch_Shuffles);

            for (int i = 0; i < D1.Training_Data_Size; i++)
            {
                N1.Forward_Propogate(Input_Training_Data[i]);
                N1.Back_Propogate(Output_Training_Data[i]);
            }
        }

        for (int i = 0; i < D1.Testing_Data_Size; i++)
        {
            N1.Forward_Propogate(Input_Testing_Data[i]);
            cost_sum += N1.Cost_Function(Output_Testing_Data[i]);
        }

        for (int i = 0; i < P1.Total_Permutations[Permutation_run].size(); i++)
        {
            cout << P1.Total_Permutations[Permutation_run][i] << " ";
        }

        cost_value = cost_sum / D1.Testing_Data_Size;

        if (cost_value > high_cost)
        {
            high_cost = cost_value;
            High_Cost_Permutation.clear();
            High_Cost_Permutation = P1.Total_Permutations[Permutation_run];
        }

        if (cost_value < low_cost)
        {
            low_cost = cost_value;
            Low_Cost_Permutation.clear();
            Low_Cost_Permutation = P1.Total_Permutations[Permutation_run];
        }

        cout << "      Average Cost: " << (cost_sum / D1.Testing_Data_Size) << endl;

        //Resetting
        cost_sum = 0;
    }

    cout << endl << "Low Permutation: ";
    for (int i = 0; i < Low_Cost_Permutation.size(); i++)
    {
        cout << Low_Cost_Permutation[i] << " ";
    }
    cout << "       Cost: " << low_cost;


    cout << endl << "High Permutation: ";
    for (int i = 0; i < High_Cost_Permutation.size(); i++)
    {
        cout << High_Cost_Permutation[i] << " ";
    }
    cout << "       Cost: " << high_cost << endl;
}

void RunFunctions::Network_Generator_Text()
{
    //Creating Network
    Neural_Network N1;

    N1.No_Rand_Default_Value_Weights = Run_Data.All_Weight_Initial;
    N1.No_Rand_Default_Value_Biases = Run_Data.All_Bias_Initial;

    N1.Rand_On = Run_Data.Rand_On;
    N1.Rand_High_Range = Run_Data.High_Range;
    N1.Rand_Low_Range = Run_Data.Low_Range;
    N1.Rand_Decimal_Multiplier = Run_Data.Decimal_Multiplier;

    N1.Learning_Rate = Run_Data.Learning_Rate;

    //Creating Initial Layer Laout
    for (int i = 0; i < Run_Data.Layer_Layout.size(); i++)
    {
        N1.ADD_Layer(Run_Data.Layer_Layout[i], 0);
    }

    //Grabbing Data
    Data D1;

    D1.First_Layer_Size = Run_Data.Layer_Layout[0];
    D1.Last_Layer_Size = Run_Data.Layer_Layout[Run_Data.Layer_Layout.size() - 1];

    if (Run_Data.Load_Training_Data) { D1.GRAB_Training_Data(Run_Data.Training_Input_File, Run_Data.Training_Output_File); }
    if (Run_Data.Load_Testing_Data) { D1.GRAB_Testing_Data(Run_Data.Testing_Input_File, Run_Data.Testing_Output_File); }

    //Setting up Randomization range
    D1.high_range = Run_Data.Data_Creation_High_Range;
    D1.low_range = Run_Data.Data_Creation_Low_Range;
    D1.decimal_numbers = Run_Data.Data_Creation_Decimal_Multiplier;

    if (Run_Data.Create_Training_Data) { D1.CREATE_Training_Data(Run_Data.Add_on_Training_Data, Run_Data.Create_Training_Data_Size); }
    if (Run_Data.Create_Testing_Data) { D1.CREATE_Testing_Data(Run_Data.Add_on_Testing_Data, Run_Data.Create_Testing_Data_Size); }

    //Safety to make sure there is testing and training data
    if (D1.Training_Data_Size == 0 || D1.Testing_Data_Size == 0)
    {
        std::cout << "ERROR: Training or Testing Data was not created" << std::endl;
        return;
    }

    D1.PRINT_Training_Data();
    D1.PRINT_Testing_Data();

    //These two vectors hold all of the input and output training data
    vector<vector<long double>> Input_Training_Data;
    vector<vector<double>> Output_Training_Data;

    Input_Training_Data = D1.Input_Training_Data;
    Output_Training_Data = D1.Output_Training_Data;

    //These two vectors hold all of the input and output testing data
    vector<vector<long double>> Input_Testing_Data;
    vector<vector<double>> Output_Testing_Data;

    Input_Testing_Data = D1.Input_Testing_Data;
    Output_Testing_Data = D1.Output_Testing_Data;

    //Setting up shuffling instructions
    D1.SETUP_RANDOMIZE_Shuffle(Run_Data.Epoch_Shuffles);


    //Grabbing Permutations
    Permutations P1;

    //Holds all desired Permutations
    vector<vector<int>> permutations = Run_Data.permutations;

    //BELOW is a safety feature made incase the permutation vector is not of the same size of the network length



    //Checking if the Standard_Permutation_Unit is initialized
    if (Run_Data.Standard_Permutation_Unit.size() == 0)
    {
        cout << "ERROR: Standard_Permutation_Unit is not initialized" << endl;
        return;
    }

    //Adding permutations to the permutations vector until it is of the same size as the 
    if (permutations.size() < N1.Network.size())
    {
        //This means that either the initial permutation or the final permutation of the network has not been set and thus must be set
        if (permutations.size() < 2)
        {
            //I could use a loop but it's not really worth it, this set up works better

            //Seeing if the permutation vector is zero then adding a permutation, this will then activate the next if statement
            if (permutations.size() == 0) { permutations.insert(permutations.begin() + permutations.size(), Run_Data.Standard_Permutation_Unit); }

            //adding one permutation if there already is one
            if (permutations.size() == 1) { permutations.insert(permutations.begin() + (permutations.size() - 1), Run_Data.Standard_Permutation_Unit); }
        }

        //Adds a Standard_Permutation_Unit until the size of the permutations vector is of the same size as the network
        for (int addition = permutations.size(); addition < N1.Network.size(); addition++) { permutations.insert(permutations.begin() + (permutations.size() - 2), Run_Data.Standard_Permutation_Unit); }
    }
    else if (permutations.size() > N1.Network.size())
    {
        cout << "ERROR: The initial permutations vector is larger than the network" << endl;
        return;
    }


    //Hold the average cost function with testing data
    double cost = 0;

    //holds all trial information
    Trial_Holder Temp_Trail_holder;
    Temp_Trail_holder.average_cost = 10000; //Updating Temp_Trail_holder cost so that a cost min can be found

    vector<Trial_Holder> Trials;

    //Holds the position of the middle of the Trials range
    int position;
    int low_range = 0, high_range = Trials.size() - 1;

    //used to stop loop
    bool run = true;

    //Lamda function to run general forward and back prop algorithm as well as testing
    auto Testing_Training_Algorithm = [&]()
        {
            std::cout << "Running Testing Training Algorithm" << endl;

            //Running Permutation on code 
            for (int Permutation_run = 0; Permutation_run < P1.Total_Permutations.size(); Permutation_run++)
            {
                std::cout << "Permutation Run: " << Permutation_run << endl;

                std::cout << "Updating Activation Function Layout Data" << endl;
                //Setting up Activation Functions Per Layer based on Permutations
                N1.Act_Func_Selection.clear();
                N1.Act_Func_Selection = P1.Total_Permutations[Permutation_run];

                cout << "Activation Function Layout: ";
                for (int i = 0; i < N1.Act_Func_Selection.size(); i++)
                {
                    cout << N1.Act_Func_Selection[i] << " ";
                }

                std::cout << endl << "Running Training Main Loop" << endl;
                //Main Learning Loop
                for (int runs = 0; runs < Run_Data.Runs_Through_Epoch; runs++)
                {
                    //Running standard epoch so shuffles are same for each iteration
                    D1.Standard_RANDOMIZE_Epoch();

                    for (int i = 0; i < D1.Training_Data_Size; i++)
                    {
                        N1.Forward_Propogate(D1.Input_Training_Data[i]);
                        N1.Back_Propogate(D1.Output_Training_Data[i]);
                    }
                }

                std::cout << "Running Testing Data" << endl;
                //Testing Permutation and getting sum of all costs
                for (int i = 0; i < D1.Testing_Data_Size; i++)
                {
                    N1.Forward_Propogate(D1.Input_Testing_Data[i]);

                    cost += N1.Cost_Function(D1.Output_Testing_Data[i]);
                    //cout << "Cost: " << cost << endl;
                }

                //Calculating cost function
                cost /= D1.Testing_Data_Size;

                std::cout << "Average Cost: " << cost << endl;

                std::cout << "Resetting Data" << endl;
                //Resetting all Training and Testing data positions after it's been shuffled
                D1.Input_Training_Data.clear();
                D1.Input_Training_Data = Input_Training_Data;
                D1.Output_Training_Data.clear();
                D1.Output_Training_Data = Output_Training_Data;

                D1.Input_Testing_Data.clear();
                D1.Input_Testing_Data = Input_Testing_Data;
                D1.Output_Testing_Data.clear();
                D1.Output_Testing_Data = Output_Testing_Data;

                //This doesn't allow for two cost functions that are excatly the same
                if (cost < Temp_Trail_holder.average_cost)
                {
                    std::cout << "Changing cost" << endl;

                    //Updating newer better cost values and activation function layout
                    Temp_Trail_holder.average_cost = cost;
                    Temp_Trail_holder.ActFunc_Layout = N1.Act_Func_Selection;

                    //Clearing the node_layout vector so I can add a different 
                    Temp_Trail_holder.Node_Layout.clear();

                    //Adding layer information to Temp_Trial_holder
                    for (int i = 0; i < N1.Network.size(); i++) { Temp_Trail_holder.Node_Layout.push_back(N1.Network[i].Node_list.size()); }
                }

                cost = 0;
            }

            std::cout << endl << endl;
        };

    //Lamda function to run Binary sort algorithm
    auto Linear_Sort_Algorithm = [&]()
        {
            cout << "Running Linear Search Algorithm on cost: " << Temp_Trail_holder.average_cost << endl;

            cout << "Node Layout: ";
            for (int i = 0; i < Temp_Trail_holder.Node_Layout.size(); i++)
            {
                cout << Temp_Trail_holder.Node_Layout[i] << " ";
            }
            cout << endl;

            //Seeing if there are any elements in the vector, if so compare them and find a spot to insert or push_back
            if (Trials.size() != 0)
            {
                cout << "More than element one in Trials vector" << endl;
                cout << "Trials.size: " << Trials.size() << endl;

                for (int i = 0; i < Trials.size(); i++)
                {
                    //If the new value is lower than the cost compared insert new value into Trials vector
                    if (Temp_Trail_holder.average_cost < Trials[i].average_cost)
                    {
                        Trials.insert(Trials.begin() + i, Temp_Trail_holder);
                        break;
                    }

                    //If the new cost value is not smaller than any other cost value it must be larger than all, push back value
                    else if (i == (Trials.size() - 1))
                    {
                        Trials.push_back(Temp_Trail_holder);
                        break;
                    }
                }
            }
            //If this is the first element in the vector add it on right away
            else
            {
                cout << "Adding new element to Trials vector" << endl;
                Trials.push_back(Temp_Trail_holder);
            }

            cout << "Done Linear Search Algoroithm" << endl << endl;
        };


    double best_average_cost;


    N1.SAFETY_Run();

    //
    //Running Testing and Training Algorithm as well as Binary Sort Algorithm on initial layout to create a baseline
    //

    //Generating permutation data for initial layout
    P1.Permutation_Generator(permutations, true);

    //Running Training Algorithm
    Testing_Training_Algorithm();

    //Sorting Output with lowest cost in Trials vector
    Linear_Sort_Algorithm();

    //Creating baseline best cost function
    best_average_cost = Trials[0].average_cost;

    //Each time this loop runs through once it finds the next best (if there is one) version of the network to minimize average cost function data
    for (int Generation_Number = 0; Generation_Number < Run_Data.Max_Generation_Runs; Generation_Number++)
    {

        cout << endl << "GENERATION NUMBER: " << Generation_Number << endl << endl;

        //   
        //FOR ADDING INDIVIDUAL NODES TO EACH LAYER AND EVALUATING COST
        //

        //Generating permutation data for layers
        P1.Permutation_Generator(permutations, true);

        //Adding individual node to each layer (except the first and last) and seeing what is does to the cost function
        for (int layer = 1; layer < N1.Network.size() - 1; layer++)
        {
            //Adding a node to layer "layer"
            N1.ADD_Node(layer, 1);

            cout << "Network Layout: ";
            for (int i = 0; i < N1.Network.size(); i++)
            {
                cout << N1.Network[i].Node_list.size() << " ";
            }
            cout << endl;

            //Resetting weight and bias values to random values within range
            N1.RESET_Values();

            //Updating Temp_Trail_holder cost so that other cost mins can be added
            Temp_Trail_holder.average_cost = 100000;

            //Running Training Algorithm
            Testing_Training_Algorithm();

            //Sorting Output with lowest cost in Trials vector
            Linear_Sort_Algorithm();

            //Deleting Node Added
            N1.DELETE_Node(layer, 1);
        }

        cout << endl << "ADDING NEW NODES" << endl;

        //
        //FOR ADDING A LAYER AND EVALUATING COST
        //

        //Adding Layer in second last spot in network
        N1.ADD_Layer(1, 0, N1.Network.size() - 1);               //changed -2 TO -1, CHANGE IF ERROR

        cout << "Network Layout: ";
        for (int i = 0; i < N1.Network.size(); i++)
        {
            cout << N1.Network[i].Node_list.size() << " ";
        }
        cout << endl;

        //Adding New permutation posibility data to permutation vector so that it affects the new layer added
        permutations.insert(permutations.begin() + (permutations.size() - 2), Run_Data.Standard_Permutation_Unit);

        //Running Permutation Generator Algorithm
        P1.Permutation_Generator(permutations, true);

        //Resetting weight and bias values to random values within range
        N1.RESET_Values();

        //Updating Temp_Trail_holder cost so that other cost mins can be added
        Temp_Trail_holder.average_cost = 100000;

        //Running Training Algorithm
        Testing_Training_Algorithm();

        //Sorting Output with lowest cost in Trials vector
        Linear_Sort_Algorithm();

        //Updating Temp_Trail_holder cost so that other cost mins can be added
        Temp_Trail_holder.average_cost = 100000;

        //Deleting layer added
        N1.DELETE_Layer(N1.Act_Func_Selection.size() - 2);

        //Clearing added layer from permutation vector
        permutations.erase(permutations.begin() + (permutations.size() - 2));

        //
        //FOR EVALUATING WHICH GENERATION IS THE BEST AND CONTINUING FROM THERE
        //


        //Exiting out if no better network is made or if all user specified generations have been made
        if ((Trials[0].average_cost >= best_average_cost) || (Generation_Number == Run_Data.Max_Generation_Runs - 1))
        {
            cout << "MAX Generation Run: " << Generation_Number + 1 << endl;

            //Printing out all Trials data in order of lowest to highest cost function
            for (int i = 0; i < Trials.size(); i++)
            {
                for (int x = 0; x < Trials[i].Node_Layout.size(); x++) { std::cout << Trials[i].Node_Layout[x] << " "; }

                std::cout << "        Activation Function Layout: ";
                for (int x = 0; x < Trials[i].ActFunc_Layout.size(); x++) { std::cout << Trials[i].ActFunc_Layout[x] << " "; }

                std::cout << "        Average Cost: " << Trials[i].average_cost << endl;
            }


            //For exiting out of loop
            Generation_Number = Run_Data.Max_Generation_Runs;
        }
        else if (Trials[0].average_cost < best_average_cost)
        {

            cout << endl << endl << "NEW GENERATION" << endl;
            cout << "Past Best Layout: ";
            for (int i = 0; i < Trials[0].Node_Layout.size(); i++)
            {
                cout << Trials[0].Node_Layout[i] << ", ";
            }
            cout << endl << "Past Best Layout Average Cost: " << Trials[0].average_cost << endl << endl;

            best_average_cost = Trials[0].average_cost;

            //If the network that is currently being use matches the node layout then this must mean a node was added in which case I can find where and reput it there
            if (N1.Network.size() == Trials[0].Node_Layout.size())
            {
                //Finding where the extra node is
                for (int i = 1; i < Trials[0].Node_Layout.size() - 1; i++)
                {
                    //Comparing the layout of the best network to what the first network looked like and looking for the first difference to appear
                    if (Trials[0].Node_Layout[i] > N1.Network[i].Node_list.size())
                    {
                        N1.ADD_Node(i, 1);

                        //Exiting out of loop
                        break;
                    }
                }
            }
            //This is the case where the two networks don't line up and thus it is known that an extra layer was added on so a new layer can easily be added on
            else
            {
                //Adding Layer in second last spot in network
                N1.ADD_Layer(1, 0, N1.Network.size() - 1);

                //Updating permutation vector
                //Adding New permutation posibility data to permutation vector so that it affects the new layer added
                permutations.insert(permutations.begin() + (permutations.size() - 2), Run_Data.Standard_Permutation_Unit);
            }
        }
    }
}
void RunFunctions::Network_Generator() 
{
    //Creating Network
    Neural_Network N1;

    N1.No_Rand_Default_Value_Weights = Run_Data.All_Weight_Initial;
    N1.No_Rand_Default_Value_Biases = Run_Data.All_Bias_Initial;

    N1.Rand_On = Run_Data.Rand_On;
    N1.Rand_High_Range = Run_Data.High_Range;
    N1.Rand_Low_Range = Run_Data.Low_Range;
    N1.Rand_Decimal_Multiplier = Run_Data.Decimal_Multiplier;

    N1.Learning_Rate = Run_Data.Learning_Rate;

    //Creating Initial Layer Laout
    for (int i = 0; i < Run_Data.Layer_Layout.size(); i++)
    {
        N1.ADD_Layer(Run_Data.Layer_Layout[i], 0);
    }

    //Grabbing Data
    Data D1;

    D1.First_Layer_Size = Run_Data.Layer_Layout[0];
    D1.Last_Layer_Size = Run_Data.Layer_Layout[Run_Data.Layer_Layout.size() - 1];

    if (Run_Data.Load_Training_Data) { D1.GRAB_Training_Data(Run_Data.Training_Input_File, Run_Data.Training_Output_File); }
    if (Run_Data.Load_Testing_Data) { D1.GRAB_Testing_Data(Run_Data.Testing_Input_File, Run_Data.Testing_Output_File); }

    //Setting up Randomization range
    D1.high_range = Run_Data.Data_Creation_High_Range;
    D1.low_range = Run_Data.Data_Creation_Low_Range;
    D1.decimal_numbers = Run_Data.Data_Creation_Decimal_Multiplier;

    if (Run_Data.Create_Training_Data) { D1.CREATE_Training_Data(Run_Data.Add_on_Training_Data, Run_Data.Create_Training_Data_Size); }
    if (Run_Data.Create_Testing_Data) { D1.CREATE_Testing_Data(Run_Data.Add_on_Testing_Data, Run_Data.Create_Testing_Data_Size); }

    //Safety to make sure there is testing and training data
    if (D1.Training_Data_Size == 0 || D1.Testing_Data_Size == 0)
    {
        std::cout << "ERROR: Training or Testing Data was not created" << std::endl;
        return;
    }

    //These two vectors hold all of the input and output training data
    vector<vector<long double>> Input_Training_Data;
    vector<vector<double>> Output_Training_Data;

    Input_Training_Data = D1.Input_Training_Data;
    Output_Training_Data = D1.Output_Training_Data;

    //These two vectors hold all of the input and output testing data
    vector<vector<long double>> Input_Testing_Data;
    vector<vector<double>> Output_Testing_Data;

    Input_Testing_Data = D1.Input_Testing_Data;
    Output_Testing_Data = D1.Output_Testing_Data;

    //Setting up shuffling instructions
    D1.SETUP_RANDOMIZE_Shuffle(Run_Data.Epoch_Shuffles);


    //Grabbing Permutations
    Permutations P1;

    //Holds all desired Permutations
    vector<vector<int>> permutations = Run_Data.permutations;

    //BELOW is a safety feature made incase the permutation vector is not of the same size of the network length



    //Checking if the Standard_Permutation_Unit is initialized
    if (Run_Data.Standard_Permutation_Unit.size() == 0)
    {
        cout << "ERROR: Standard_Permutation_Unit is not initialized" << endl;
        return;
    }

    //Adding permutations to the permutations vector until it is of the same size as the 
    if (permutations.size() < N1.Network.size())
    {
        //This means that either the initial permutation or the final permutation of the network has not been set and thus must be set
        if (permutations.size() < 2)
        {
            //I could use a loop but it's not really worth it, this set up works better

            //Seeing if the permutation vector is zero then adding a permutation, this will then activate the next if statement
            if (permutations.size() == 0) { permutations.insert(permutations.begin() + permutations.size(), Run_Data.Standard_Permutation_Unit); }

            //adding one permutation if there already is one
            if (permutations.size() == 1) { permutations.insert(permutations.begin() + (permutations.size() - 1), Run_Data.Standard_Permutation_Unit); }
        }

        //Adds a Standard_Permutation_Unit until the size of the permutations vector is of the same size as the network
        for (int addition = permutations.size(); addition < N1.Network.size(); addition++) { permutations.insert(permutations.begin() + (permutations.size() - 2), Run_Data.Standard_Permutation_Unit); }
    }
    else if (permutations.size() > N1.Network.size())
    {
        cout << "ERROR: The initial permutations vector is larger than the network" << endl;
        return;
    }


    //Hold the average cost function with testing data
    double cost = 0;

    //holds all trial information
    Trial_Holder Temp_Trail_holder;
    Temp_Trail_holder.average_cost = 10000; //Updating Temp_Trail_holder cost so that a cost min can be found

    vector<Trial_Holder> Trials;

    //Holds the position of the middle of the Trials range
    int position;
    int low_range = 0, high_range = Trials.size() - 1;

    //used to stop loop
    bool run = true;

    //Lamda function to run general forward and back prop algorithm as well as testing
    auto Testing_Training_Algorithm = [&]()
    {
        //Running Permutation on code 
        for (int Permutation_run = 0; Permutation_run < P1.Total_Permutations.size(); Permutation_run++)
        {
            //Setting up Activation Functions Per Layer based on Permutations
            N1.Act_Func_Selection.clear();
            N1.Act_Func_Selection = P1.Total_Permutations[Permutation_run];

            //Main Learning Loop
            for (int runs = 0; runs < Run_Data.Runs_Through_Epoch; runs++)
            {
                //Running standard epoch so shuffles are same for each iteration
                D1.Standard_RANDOMIZE_Epoch();

                for (int i = 0; i < D1.Training_Data_Size; i++)
                {
                    N1.Forward_Propogate(D1.Input_Training_Data[i]);
                    N1.Back_Propogate(D1.Output_Training_Data[i]);
                }
            }

            //Testing Permutation and getting sum of all costs
            for (int i = 0; i < D1.Testing_Data_Size; i++)
            {
                N1.Forward_Propogate(D1.Input_Testing_Data[i]);

                cost += N1.Cost_Function(D1.Output_Testing_Data[i]);
                //cout << "Cost: " << cost << endl;
            }

            //Calculating cost function
            cost /= D1.Testing_Data_Size;

            //Resetting all Training and Testing data positions after it's been shuffled
            D1.Input_Training_Data.clear();
            D1.Input_Training_Data = Input_Training_Data;
            D1.Output_Training_Data.clear();
            D1.Output_Training_Data = Output_Training_Data;

            D1.Input_Testing_Data.clear();
            D1.Input_Testing_Data = Input_Testing_Data;
            D1.Output_Testing_Data.clear();
            D1.Output_Testing_Data = Output_Testing_Data;

            //This doesn't allow for two cost functions that are excatly the same
            if (cost < Temp_Trail_holder.average_cost)
            {
                //Updating newer better cost values and activation function layout
                Temp_Trail_holder.average_cost = cost;
                Temp_Trail_holder.ActFunc_Layout = N1.Act_Func_Selection;

                //Clearing the node_layout vector so I can add a different 
                Temp_Trail_holder.Node_Layout.clear();

                //Adding layer information to Temp_Trial_holder
                for (int i = 0; i < N1.Network.size(); i++) { Temp_Trail_holder.Node_Layout.push_back(N1.Network[i].Node_list.size()); }
            }

            cost = 0;
        }
    };

    //Lamda function to run Binary sort algorithm
    auto Linear_Sort_Algorithm = [&]()
    {
        //Seeing if there are any elements in the vector, if so compare them and find a spot to insert or push_back
        if (Trials.size() != 0)
        {
            for (int i = 0; i < Trials.size(); i++)
            {
                //If the new value is lower than the cost compared insert new value into Trials vector
                if (Temp_Trail_holder.average_cost < Trials[i].average_cost)
                {
                    Trials.insert(Trials.begin() + i, Temp_Trail_holder);
                    break;
                }

                //If the new cost value is not smaller than any other cost value it must be larger than all, push back value
                else if (i == (Trials.size() - 1))
                {
                    Trials.push_back(Temp_Trail_holder);
                    break;
                }
            }
        }
        //If this is the first element in the vector add it on right away
        else
        {
            Trials.push_back(Temp_Trail_holder);
        }
    };


    double best_average_cost;


    N1.SAFETY_Run();

    //
    //Running Testing and Training Algorithm as well as Binary Sort Algorithm on initial layout to create a baseline
    //

    //Generating permutation data for initial layout
    P1.Permutation_Generator(permutations, true);

    //Running Training Algorithm
    Testing_Training_Algorithm();

    //Sorting Output with lowest cost in Trials vector
    Linear_Sort_Algorithm();

    //Creating baseline best cost function
    best_average_cost = Trials[0].average_cost;

    //Each time this loop runs through once it finds the next best (if there is one) version of the network to minimize average cost function data
    for (int Generation_Number = 0; Generation_Number < Run_Data.Max_Generation_Runs; Generation_Number++)
    {

        cout << "GENERATION NUMBER: " << Generation_Number << endl;

        //   
        //FOR ADDING INDIVIDUAL NODES TO EACH LAYER AND EVALUATING COST
        //

        //Generating permutation data for layers
        P1.Permutation_Generator(permutations, true);

        //Adding individual node to each layer (except the first and last) and seeing what is does to the cost function
        for (int layer = 1; layer < N1.Network.size() - 1; layer++)
        {
            //Adding a node to layer "layer"
            N1.ADD_Node(layer, 1);

            //Resetting weight and bias values to random values within range
            N1.RESET_Values();

            //Updating Temp_Trail_holder cost so that other cost mins can be added
            Temp_Trail_holder.average_cost = 100000;

            //Running Training Algorithm
            Testing_Training_Algorithm();

            //Sorting Output with lowest cost in Trials vector
            Linear_Sort_Algorithm();

            //Deleting Node Added
            N1.DELETE_Node(layer, 1);
        }

        //
        //FOR ADDING A LAYER AND EVALUATING COST
        //

        //Adding Layer in second last spot in network
        N1.ADD_Layer(1, 0, N1.Network.size() - 1);               //changed -2 TO -1, CHANGE IF ERROR

        //Adding New permutation posibility data to permutation vector so that it affects the new layer added
        permutations.insert(permutations.begin() + (permutations.size() - 2), Run_Data.Standard_Permutation_Unit);

        //Running Permutation Generator Algorithm
        P1.Permutation_Generator(permutations, true);

        //Resetting weight and bias values to random values within range
        N1.RESET_Values();

        //Updating Temp_Trail_holder cost so that other cost mins can be added
        Temp_Trail_holder.average_cost = 100000;

        //Running Training Algorithm
        Testing_Training_Algorithm();

        //Sorting Output with lowest cost in Trials vector
        Linear_Sort_Algorithm();

        //Updating Temp_Trail_holder cost so that other cost mins can be added
        Temp_Trail_holder.average_cost = 100000;

        //Deleting layer added
        N1.DELETE_Layer(N1.Act_Func_Selection.size() - 2);

        //Clearing added layer from permutation vector
        permutations.erase(permutations.begin() + (permutations.size() - 2));

        //
        //FOR EVALUATING WHICH GENERATION IS THE BEST AND CONTINUING FROM THERE
        //


        //Exiting out if no better network is made or if all user specified generations have been made
        if ((Trials[0].average_cost >= best_average_cost) || (Generation_Number == Run_Data.Max_Generation_Runs - 1))
        {
            cout << "MAX Generation Run: " << Generation_Number + 1 << endl;

            //Printing out all Trials data in order of lowest to highest cost function
            for (int i = 0; i < Trials.size(); i++)
            {
                for (int x = 0; x < Trials[i].Node_Layout.size(); x++) { std::cout << Trials[i].Node_Layout[x] << " "; }

                std::cout << "        Activation Function Layout: ";
                for (int x = 0; x < Trials[i].ActFunc_Layout.size(); x++) { std::cout << Trials[i].ActFunc_Layout[x] << " "; }

                std::cout << "        Average Cost: " << Trials[i].average_cost << endl;
            }


            //For exiting out of loop
            Generation_Number = Run_Data.Max_Generation_Runs;
        }
        else if (Trials[0].average_cost < best_average_cost)
        {
            best_average_cost = Trials[0].average_cost;

            //If the network that is currently being use matches the node layout then this must mean a node was added in which case I can find where and reput it there
            if (N1.Network.size() == Trials[0].Node_Layout.size())
            {
                //Finding where the extra node is
                for (int i = 1; i < Trials[0].Node_Layout.size() - 1; i++)
                {
                    //Comparing the layout of the best network to what the first network looked like and looking for the first difference to appear
                    if (Trials[0].Node_Layout[i] > N1.Network[i].Node_list.size())
                    {
                        N1.ADD_Node(i, 1);

                        //Exiting out of loop
                        break;
                    }
                }
            }
            //This is the case where the two networks don't line up and thus it is known that an extra layer was added on so a new layer can easily be added on
            else
            {
                //Adding Layer in second last spot in network
                N1.ADD_Layer(1, 0, N1.Network.size() - 1);

                //Updating permutation vector
                //Adding New permutation posibility data to permutation vector so that it affects the new layer added
                permutations.insert(permutations.begin() + (permutations.size() - 2), Run_Data.Standard_Permutation_Unit);
            }
        }
    }
}

//For doing standard one run forward and back propogations
void RunFunctions::Standard_Run()
{
    //Creating Network
    Neural_Network N1;

    N1.Learning_Rate = Run_Data.Learning_Rate;

    //CHECK IF STATEMENT BELOW, NEEDS TESTING!!!!!!!!!!!!!!!!!!
    //ALSO, PUT IN BIN SAVE FUNCTION, NOT YET DONE!!!!!!!!!!!!!

    //If the data is either created or loaded from a txt file (not the bin file)
    if (!Run_Data.Load_Weight_Bias_Data_Bin)
    {
        N1.No_Rand_Default_Value_Weights = Run_Data.All_Weight_Initial;
        N1.No_Rand_Default_Value_Biases = Run_Data.All_Bias_Initial;

        N1.Rand_On = Run_Data.Rand_On;
        N1.Rand_High_Range = Run_Data.High_Range;
        N1.Rand_Low_Range = Run_Data.Low_Range;
        N1.Rand_Decimal_Multiplier = Run_Data.Decimal_Multiplier;

        //Creating Initial Layer Laout
        for (int i = 0; i < Run_Data.Layer_Layout.size(); i++)
        {
            N1.ADD_Layer(Run_Data.Layer_Layout[i], 0);
        }

        if (Run_Data.Act_Func_Layout.size() != N1.Network.size())
        {
            cout << "Activation Function Vector does not match layout size" << endl;
            return;
        }

        //Setting Activation functions
        N1.Act_Func_Selection = Run_Data.Act_Func_Layout;

        //For loading data out of file if user chooses
        N1.FILE_Store_Weights = Run_Data.Store_Weights_File;
        N1.FILE_Store_Biases = Run_Data.Store_Bias_File;

        //For loading data if Run_Data.Load_Data is on
        if (Run_Data.Load_Weight_Bias_Data) { N1.LOAD_Network_Text(); }
    }
    //If the data is being loaded from a bin file
    else
    {
        N1.LOAD_Network_Binary(true);
    }

    //Creating Data Set Object
    Data D1;

    //Describing Network Layout for both creating data and for loading data
    D1.First_Layer_Size = N1.Network[0].Node_list.size();
    D1.Last_Layer_Size = N1.Network[N1.Network.size() - 1].Node_list.size();

    //Loading Training and Testing data from files if asked
    if (Run_Data.Load_Training_Data) { D1.GRAB_Training_Data(Run_Data.Training_Input_File, Run_Data.Training_Output_File); }
    if (Run_Data.Load_Testing_Data) { D1.GRAB_Testing_Data(Run_Data.Testing_Input_File, Run_Data.Testing_Output_File); }

    //Setting Up Training and Testing data from files if asked
    if (Run_Data.Create_Training_Data) { D1.CREATE_Training_Data(Run_Data.Add_on_Training_Data, Run_Data.Create_Training_Data_Size); }
    if (Run_Data.Create_Testing_Data) { D1.CREATE_Testing_Data(Run_Data.Add_on_Testing_Data, Run_Data.Create_Testing_Data_Size); }

    N1.Print_Whole_Network();
    std::cout << std::endl;

    //Setting Up standard epoch if asked and running forward and back propogation algorithm using standarized shuffles
    if (Run_Data.Use_Standard_Epoch)
    {
        D1.SETUP_RANDOMIZE_Shuffle(Run_Data.Epoch_Shuffles);

        for (int i = 0; i < Run_Data.Runs_Through_Epoch; i++)
        {
            D1.Standard_RANDOMIZE_Epoch();

            for (int x = 0; x < D1.Training_Data_Size; x++)
            {
                N1.Forward_Propogate(D1.Input_Training_Data[i]);
                N1.Back_Propogate(D1.Output_Training_Data[i]);
            }
        }
    }
    else //Runing forward and back propogation algorithm with randomized epoch shuffles
    {
        // for (int i = 0; i < Run_Data.Runs_Through_Epoch; i++)
        for(int i = 0; i < 1; i++)
        {
            D1.RANDOMIZE_Epoch(Run_Data.Epoch_Shuffles);

            //for (int x = 0; x < D1.Training_Data_Size; x++)
            for(int x = 0; x < 2; x++)
            {
                N1.Forward_Propogate(D1.Input_Training_Data[i]);
                N1.Back_Propogate(D1.Output_Training_Data[i]);

                N1.Print_Whole_Network();
                std::cout << std::endl;
            }
        }
    }

    if (Run_Data.Save_Weight_Bias_Data) { N1.SAVE_Network_Text(Run_Data.erase_files); }
    if (Run_Data.Save_Weight_Bias_Data_Bin) { N1.SAVE_Network_Binary(); }

    //If testing data was either loaded or created it can be assumed that the testing desired to take place
    if (Run_Data.Create_Testing_Data || Run_Data.Add_on_Testing_Data)
    {
        //For average cost
        long double cost_sum = 0;

        for (int i = 0; i < D1.Testing_Data_Size; i++)
        {
            N1.Forward_Propogate(D1.Input_Testing_Data[i]);
            cost_sum += N1.Cost_Function(D1.Output_Testing_Data[i]);
        }

        cout << endl << "Cost Function Average: " << cost_sum / D1.Testing_Data_Size << endl;
    }
}

//For plotting the data of a network within a range
void RunFunctions::Plot_Network(double low_point, double high_point, double number_of_points)
{
    //Creating Network
    Neural_Network N1;

    //Setting Network Up
    N1.LOAD_Network_Binary(true);

    // Opening Plotting txt file
    ofstream Plot_File(Run_Data.Plotting_Weight_Bias_File);

    //Safety Checking
    if (low_point >= high_point) { N1.Error("Plot_Network low_point greater than or equal to high_point"); }

    //Getting each increment of data point
    double increments = (high_point - low_point) / (number_of_points - 1);
    std::vector<long double> data_input;
    data_input.push_back(low_point);

    std::cout << "Data Input: " << data_input[0] << std::endl;

    N1.Forward_Propogate(data_input);

    while (data_input[0] <= high_point)
    {
        //Running Forward Prop on network with one of the data_input's
        N1.Forward_Propogate(data_input);

        //Saving final network value
        Plot_File << data_input[0] << " " << N1.Network[N1.Network.size() - 1].Node_list[0] << endl;

        //Increasing data
        data_input[0] += increments;
    }
    Plot_File << "*";

    Plot_File.close();
}

void RunFunctions::Run_Map(bool use_discrete)
{
    //Making sure the discrete object is declared
    if (use_discrete && (Discrete_Object_RunFunctions == nullptr))
    {
        std::cout << "ERROR: No discrete class ptr passed to RunFunctions.Run_Map" << endl;
        return;
    }

    const int size_x = 9, size_y = 9;       double area = size_x * size_y;
    const int shift_x = 5, shift_y = 5;

    int count = 0;
    vector<int> run_tests = { 500, 1000, 2000, 5000, 10000, 20000, 50000 };

    MAP test_map;

    test_map.create_map(size_y, size_x, 0);
    for (int y = 2; y < 7; y++)
    {
        for (int x = 2; x < 7; x++)
        {
            test_map.change_value(y, x, 1);
        }
    }
    test_map.print_map();

    Neural_Network map_net;

    map_net.Rand_On = true;
    map_net.Rand_Low_Range = -3.5;
    map_net.Rand_High_Range = 3.5;
    map_net.Rand_Decimal_Multiplier = 100;

    map_net.Learning_Rate = 0.001;

    map_net.SAFETY_Run();

    map_net.ADD_Layer(2, 0);
    map_net.ADD_Layer(4, 3);
    map_net.ADD_Layer(4, 3);
    map_net.ADD_Layer(2, 0);

    //Setting the discrete object
    map_net.Discrete_Object_Network = Discrete_Object_RunFunctions;

    //Making the network discrete if needed 
    if (use_discrete) map_net.Discretify();

    vector<double> zero_correct;   zero_correct.push_back(1);  zero_correct.push_back(0);
    vector<double> ones_correct;   ones_correct.push_back(0);  ones_correct.push_back(1);

    vector<long double> coords_input;   coords_input.push_back(0);   coords_input.push_back(0);

    map_net.Print_Whole_Network();

    // Initialize random seed
    // srand(time(0));

    unsigned int training_data_map[size_y][size_x];
    for (int y = 0; y < size_y; y++) for (int x = 0; x < size_x; x++) { training_data_map[y][x] = 0; }

    int correct = 0;
    double ratio = 0;

    for (int i = 1; i <= run_tests[run_tests.size() - 1]; i++)
    {
        int x = (rand() % size_x);
        int y = (rand() % size_y);

        coords_input[0] = y - shift_y;
        coords_input[1] = x - shift_x;

        training_data_map[y][x]++;

        //        cout << "Coords: (" << coords_input[0] << ", " << coords_input[1] << ")";
        map_net.Forward_Propogate_SoftMax(coords_input);

        //        cout << "         Output: " << map_net.Network[map_net.Network.size() - 1].Node_list[0] << "  |  " << map_net.Network[map_net.Network.size() - 1].Node_list[1] << endl;

        if (test_map.look_up_val(y, x) == 0)
        {
            if (!use_discrete)  map_net.Back_Propogate_SoftMax(zero_correct);
            else map_net.Back_Propogate_SoftMax_Discrete(zero_correct);
        }
        if (test_map.look_up_val(y, x) == 1)
        {
            if (!use_discrete) map_net.Back_Propogate_SoftMax(ones_correct);
            else map_net.Back_Propogate_SoftMax_Discrete(ones_correct);
        }

        if (run_tests[count] == i)
        {
            count++;
            correct = 0;

            for (int y = 0; y < size_y; y++)
            {
                for (int x = 0; x < size_x; x++)
                {
                    coords_input[0] = y - shift_y;
                    coords_input[1] = x - shift_x;

                    map_net.Forward_Propogate_SoftMax(coords_input);

                    if (map_net.Network[map_net.Network.size() - 1].Node_list[0] > map_net.Network[map_net.Network.size() - 1].Node_list[1]) std::cout << "0 ";
                    else std::cout << "1 ";

                    if ((map_net.Network[map_net.Network.size() - 1].Node_list[0] > map_net.Network[map_net.Network.size() - 1].Node_list[1]) && test_map.look_up_val(y, x) == 0) correct++;
                    else if ((map_net.Network[map_net.Network.size() - 1].Node_list[0] < map_net.Network[map_net.Network.size() - 1].Node_list[1]) && test_map.look_up_val(y, x) == 1) correct++;
                }
                std::cout << endl;
            }

            ratio = (correct / area);
            std::cout << "Ratio: " << ratio << "    Correct: " << correct << "    Count: " << i << endl << endl;
        }

    }

    map_net.Print_Whole_Network();

    std::cout << endl;

    for (int i = 0; i < 30; i++)
    {
        coords_input[0] = (rand() % size_x) - shift_x;
        coords_input[1] = (rand() % size_y) - shift_y;

        std::cout << "Coords: (" << coords_input[0] << ", " << coords_input[1] << ")       ";

        map_net.Forward_Propogate_SoftMax(coords_input);

        if (map_net.Network[map_net.Network.size() - 1].Node_list[0] > map_net.Network[map_net.Network.size() - 1].Node_list[1]) std::cout << "0";
        else std::cout << "1";

        std::cout << "     " << map_net.Network[map_net.Network.size() - 1].Node_list[0] << ", " << map_net.Network[map_net.Network.size() - 1].Node_list[1] << endl;
    }

    test_map.print_map();

    std::cout << endl << endl;

    for (int y = 0; y < size_y; y++)
    {
        for (int x = 0; x < size_x; x++) { std::cout << training_data_map[y][x] << " "; }
        std::cout << endl;
    }
}