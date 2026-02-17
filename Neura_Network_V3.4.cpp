#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <sstream>
#include <cstdlib>

//Including header file which has all the functions in the neural network class in it
#include "Network.h"

//Including header file which has all the functions to train the neural network
#include "Training.h"

//Including header file which has all the functions to generate permutations for mass network creation
#include "Permutations.h"

//Including header file which has all the functions to run tests and predefined programs on the network
#include "RunFunctions.h"

//Includung header file which has all the functions for creating a map for classification testing and training
#include "Map.h"

//For creating discrete values for the weights and biases for computer testing
#include "DiscreteValues.h"

using namespace std;


int main()
{
    RunFunctions test;

    //Initial Network Setup
    test.Run_Data.Layer_Layout.push_back(1);
    test.Run_Data.Layer_Layout.push_back(1);
    test.Run_Data.Layer_Layout.push_back(1);

    //Initializing Activation Function Permutations
    vector<vector<int>> Permutation_Layout = { {0,4},{0,4} };
    vector<int> standard_permutation_unit = { 0,4,5 };

    test.Run_Data.permutations = Permutation_Layout;
    test.Run_Data.Standard_Permutation_Unit = standard_permutation_unit;

    //Setting Weights to be rand value from -2.5 to 2.5
    test.Run_Data.Rand_On = true;
    test.Run_Data.High_Range = 2.5;
    test.Run_Data.Low_Range = -2.5;
    test.Run_Data.Decimal_Multiplier = 100;

    //Saving the weight value as a bin
    test.Run_Data.Save_Weight_Bias_Data_Bin = true;

    //Setting the learning rate
    test.Run_Data.Learning_Rate = 0.001;

    //Creating Training Data
    test.Run_Data.Create_Training_Data = true;
    test.Run_Data.Create_Training_Data_Size = 400;

    //Creating Testing Data
    test.Run_Data.Create_Testing_Data = true;
    test.Run_Data.Create_Testing_Data_Size = 100;

    //Data creation and testing range
    test.Run_Data.Data_Creation_High_Range = 5;
    test.Run_Data.Data_Creation_Low_Range = -5;
    test.Run_Data.Data_Creation_Decimal_Multiplier = 100;

    //Standardizing Epoch
    test.Run_Data.Use_Standard_Epoch = true;
    test.Run_Data.Epoch_Shuffles = 800;
    test.Run_Data.Runs_Through_Epoch = 4;

    //Setting Max number of generations
    test.Run_Data.Max_Generation_Runs = 9;

/*Network Generator*/
    //Finding best network
    //test.Network_Generator();
    test.Network_Generator_Text();

/*Discrete Vales*/
    Discrete discrete_values_object;

    double denominator_resistance = 2.5 * 1000;
    double R_AB = 5 * 1000;

    discrete_values_object.Create_Values(-R_AB, 256*2 + 1, (R_AB/256));
    discrete_values_object.Divide_All_Values(denominator_resistance);
    discrete_values_object.print_values(); cout << endl;

    test.Discrete_Object_RunFunctions = &discrete_values_object;
    test.Run_Map(false);
    cout << endl << endl << endl << endl;
    test.Run_Map(true);

    /*
        int i;

        i = system("start C:\\Users\\rowan\\OneDrive\\Documents\\Neural_Network_Visualizer_V15\\windowsAmd64\\Neural_Network_Visualizer__V15.exe");

        i += 0;

        return 0;
    */
    /*
    Neural_Network N1;

    N1.Rand_On = true;
    N1.Rand_High_Range = 16;
    N1.Rand_Low_Range = -16;

    N1.SAFETY_Run();

    N1.ADD_Layer(1, 0);
    N1.ADD_Layer(1, 0);
    N1.ADD_Layer(1, 0);
    */
    /*
    Neural_Network N1;
    N1.Rand_On = true;
    N1.Rand_High_Range = 58;
    N1.Rand_Low_Range = -37;

    N1.SAFETY_Run();
    N1.ADD_Layer(17, 3);
    N1.ADD_Layer(5, 1);
    N1.ADD_Layer(13, 4);
    N1.ADD_Layer(4, 2);

    N1.SAVE_Network_Text_VIS(true);

    N1.Print_Whole_Network();

    N1.SAVE_Network_Binary();
    N1.LOAD_Network_Binary(false);

    cout << endl << endl;
    N1.Print_Whole_Network();
*/

    /*
      Neural_Network N1;

      N1.Rand_On = true;
      N1.Rand_High_Range = 5;
      N1.Rand_Low_Range = -5;

      N1.SAFETY_Run();

      N1.ADD_Layer(1, 0);
      N1.ADD_Layer(5, 4);
      N1.ADD_Layer(6, 4);

      N1.SAVE_Network_Text_VIS(true);
  */
/*
    RunFunctions test;
    
    test.Run_Data.Layer_Layout.push_back(1);
    test.Run_Data.Layer_Layout.push_back(1);
    test.Run_Data.Layer_Layout.push_back(1);

    test.Run_Data.Learning_Rate = 0.001;

    test.Run_Data.Epoch_Shuffles = 800; 
    test.Run_Data.Runs_Through_Epoch = 5;

    test.Run_Data.Create_Training_Data = true;
    test.Run_Data.Create_Training_Data_Size = 400;

    test.Run_Data.Create_Testing_Data = true;
    test.Run_Data.Create_Testing_Data_Size = 200;

    test.Run_Data.Data_Creation_High_Range = 5;
    test.Run_Data.Data_Creation_Low_Range = -5;

    test.Run_Data.Save_Weight_Bias_Data_Bin = true;

    vector<vector<int>> Permutation_Layout = { {0,4},{0,4} };
    vector<int> standard_permutation_unit = { 0,4,5 };

    test.Run_Data.permutations = Permutation_Layout;
    test.Run_Data.Standard_Permutation_Unit = standard_permutation_unit;

    test.Run_Data.Max_Generation_Runs = 4;

    test.Network_Generator();
*/

    //test.Standard_Run();
    //test.Plot_Network(-7, 7, 200);
/*
    RunFunctions test;

    vector<int> Layer_Layout = { 1,10,1 };
    test.Run_Data.Layer_Layout = Layer_Layout;

    vector<int> Act_Funcs = { 0,5,0 };
    test.Run_Data.Act_Func_Layout = Act_Funcs;

    test.Run_Data.Learning_Rate = 0.00001;

    test.Run_Data.Epoch_Shuffles = 1600;
    test.Run_Data.Runs_Through_Epoch = 10;

    test.Run_Data.Create_Training_Data = true;
    test.Run_Data.Create_Training_Data_Size = 1000;

    test.Run_Data.Create_Testing_Data = true;
    test.Run_Data.Create_Testing_Data_Size = 500;

    test.Run_Data.Data_Creation_High_Range = 5;
    test.Run_Data.Data_Creation_Low_Range = -5;

    test.Run_Data.Save_Weight_Bias_Data_Bin = true;
    test.Run_Data.Load_Weight_Bias_Data_Bin = true;

    test.Standard_Run();
    test.Plot_Network(-7, 7, 150);
    */

  /*
  Neural_Network N1;

  N1.Rand_On = false;
  N1.No_Rand_Default_Value_Weights = 1;
  N1.No_Rand_Default_Value_Biases = 0;

  N1.ADD_Layer(1, 0);
  N1.ADD_Layer(2, 0);

  N1.LOAD_Network_Text();

  vector<long double> Input{ 1 };

  N1.Forward_Propogate_SoftMax(Input);

  N1.Print_Network_Construction();
  cout << endl;
  N1.Print_Whole_Network();
  cout << endl;
  N1.Print_Final_Nodes();

  //N1.SAVE_Network_Text(true);
  */
}



/*
BINARY SORT ALGORITHM FOR NETWORK GENERATION FUNCTION, BINARY SORT ALGORITHM DOESN'T WORK

//Lamda function to run Binary sort algorithm
    auto Binary_Sort_Algorithm = [&]()
    {
        cout << "Running Binary Sort Algorithm" << endl;

        //Binary search and insert algorithm
        if (Trials.size() != 0)
        {
            cout << "New Data" << endl;
            //Boolean insertion algorithm
            while (run)
            {
                cout << "Main Loop Run" << endl;
                //Finding middle of data
                position = ((high_range - low_range) / 2) + low_range;

                //If no more boolean searching can be done the algorithm find out where the new peice of data should be placed
                if (low_range == position)
                {
                    cout << "End found" << endl;
                    if (Temp_Trail_holder.average_cost <= Trials[position].average_cost)
                    {
                        cout << "New cost less than or equal to FINAL evaluated cost" << endl;
                        Trials.insert(Trials.begin() + position, Temp_Trail_holder);
                    }
                    else if (Temp_Trail_holder.average_cost > Trials[position].average_cost)
                    {
                        cout << "New cost greater than FINAL evaluated cost" << endl;

                        Trials.insert(Trials.begin() + high_range + 1, Temp_Trail_holder);
                    }
                    run = false;
                }
                //used to located the position in the Trials vector to hold the new data
                else if (Temp_Trail_holder.average_cost > Trials[position].average_cost)
                {
                    cout << "New cost Higher than evaluated cost" << endl;
                    low_range = position;
                }
                else if (Temp_Trail_holder.average_cost < Trials[position].average_cost)
                {
                    cout << "New cost Lower than evaluated cost" << endl;
                    high_range = position;
                }
                else
                {
                    cout << "New cost Equal to evaluated cost" << endl;

                    Trials.insert(Trials.begin() + position, Temp_Trail_holder);
                    run = false;
                }
            }
        }
        //Pushing back Temp_Trial_holder if no data is already in the Trials holder
        else
        {
            cout << "First Data" << endl;
            Trials.push_back(Temp_Trail_holder);
        }

        cout << endl << endl;
    };

*/