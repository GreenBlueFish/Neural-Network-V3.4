#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>

#include "Training.h"

using namespace std;

//Function for used for creating data
double Function(double input)
{
    return (0.2 * input * input);
}

//For generating random numbers 
double Data::random_generator()
{
    int high_range_int = high_range * decimal_numbers;
    int low_range_int = low_range * decimal_numbers;
    double random = (rand() % (high_range_int - low_range_int)) / decimal_numbers;

    //cout << "High: " << high_range << "    Low: " << low_range << "    Math: " << (high_range - low_range)  << "    Rand Math: " << (rand() % (high_range - low_range)) << "    Random: " << random << "    Final: " << (random - Rand_Low_Range) << endl;

    return (random + low_range);
}

//This Function Creates Training Data
void Data::CREATE_Training_Data(bool Add_on_data, int Amount_Training_Data)
{
    //Clearing all Training Data if Data is not wanted Added on
    if (!Add_on_data)
    {
        Input_Training_Data.clear();
        Output_Training_Data.clear();

        Training_Data_Size = 0;
    }

    double random_value;

    vector<long double> Temp_Input;
    vector<double> Temp_Output;

    for (int i = 0; i < Amount_Training_Data; i++)
    {
        //Incrementing Training Data Size counter
        Training_Data_Size++;

        for (int x = 0; x < First_Layer_Size; x++)
        {
            random_value = random_generator();

            Temp_Input.push_back(random_value);
            Temp_Output.push_back(Function(random_value));
        }

        Input_Training_Data.push_back(Temp_Input);
        Output_Training_Data.push_back(Temp_Output);

        Temp_Input.clear();
        Temp_Output.clear();
    }
}

//This Function Creates Testing Data
void Data::CREATE_Testing_Data(bool Add_on_data, int Amount_Testing_Data)
{
    //Clearing all Testing Data if Data is not wanted Added on
    if (!Add_on_data)
    {
        Input_Testing_Data.clear();
        Output_Testing_Data.clear();

        Testing_Data_Size = 0;
    }

    double random_value;

    vector<long double> Temp_Input;
    vector<double> Temp_Output;

    for (int i = 0; i < Amount_Testing_Data; i++)
    {
        //Incrementing Testing Data Size counter
        Testing_Data_Size++;

        for (int x = 0; x < Last_Layer_Size; x++)
        {
            random_value = random_generator();

            Temp_Input.push_back(random_value);
            Temp_Output.push_back(Function(random_value));
        }

        Input_Testing_Data.push_back(Temp_Input);
        Output_Testing_Data.push_back(Temp_Output);

        Temp_Input.clear();
        Temp_Output.clear();
    }
}

//Grab_Data extracts and stores the data used for training and saves it to Input_Data, and Output_Data
void Data::GRAB_Training_Data(string Input_File, string Output_File)
{
    //Vectors to holde each individual set of input data and output data
    vector<long double> temp_dd(First_Layer_Size);  //input data
    vector<double> temp_d(Last_Layer_Size);         //output data


    //Opening correct input file for forward propogation
    ifstream Train_Input(Input_File);

    string line, number_holder = "";
    int node_on = 0;

    // Going through each line and extracting the input data
    while (getline(Train_Input, line))
    {
        // Going through each character in the file and assigning it to the corresponding spot in the network
        for (int i = 0; i < line.length(); i++)
        {
            if (isdigit(line[i]) || line[i] == '-' || line[i] == '.' || line[i] == 'e') { number_holder += line[i]; }

            // making sure the previous char was not a space so this isn't done twice
            // and making sure the number_holder isn't empty
            else if (!isspace(line[i - 1]) && number_holder != "")
            {
                temp_dd[node_on] = (stold(number_holder));

                node_on++;
                number_holder = "";
            }
        }
        //Adding data set to the Input_Data 2D vector
        Input_Training_Data.push_back(temp_dd);

        //Resseting
        node_on = 0;
        number_holder = "";
    }
    Train_Input.close();



    //Opening correct output file for back propogation
    ifstream Correct_Output(Output_File);

    // Going through each line and extracting the input data
    while (getline(Correct_Output, line))
    {
        // Going through each character in the file and assigning it to the corresponding spot in the network
        for (int i = 0; i < line.length(); i++)
        {
            if (isdigit(line[i]) || line[i] == '-' || line[i] == '.' || line[i] == 'e') { number_holder += line[i]; }

            // making sure the previous char was not a space so this isn't done twice
            // and making sure the number_holder isn't empty
            else if (!isspace(line[i - 1]) && number_holder != "")
            {
                temp_d[node_on] = (stod(number_holder));

                node_on++;
                number_holder = "";
            }
        }
        Output_Training_Data.push_back(temp_d);

        node_on = 0;
        number_holder = "";
    }
    Correct_Output.close();

    Training_Data_Size = Input_Training_Data.size();
}

//Extracts and stores testing data, this could be used above but if only testing is wanted then this doesn't need to be done
void Data::GRAB_Testing_Data(string Input_File, string Output_File)
{
    //Vectors to holde each individual set of input data and output data
    vector<long double> temp_dd(First_Layer_Size);  //input data
    vector<double> temp_d(Last_Layer_Size);         //output data


    //Opening correct input file for forward propogation
    ifstream Train_Input(Input_File);

    string line, number_holder = "";
    int node_on = 0;


    // Going through each line and extracting the input data
    while (getline(Train_Input, line))
    {
        // Going through each character in the file and assigning it to the corresponding spot in the network
        for (int i = 0; i < line.length(); i++)
        {
            if (isdigit(line[i]) || line[i] == '-' || line[i] == '.' || line[i] == 'e') { number_holder += line[i]; }

            // making sure the previous char was not a space so this isn't done twice
            // and making sure the number_holder isn't empty
            else if (!isspace(line[i - 1]) && number_holder != "")
            {
                temp_dd[node_on] = (stold(number_holder));

                node_on++;
                number_holder = "";
            }
        }
        //Adding data set to the Input_Data 2D vector
        Input_Testing_Data.push_back(temp_dd);

        //Resseting
        node_on = 0;
        number_holder = "";
    }
    Train_Input.close();



    //Opening correct output file for back propogation
    ifstream Correct_Output(Output_File);

    // Going through each line and extracting the input data
    while (getline(Correct_Output, line))
    {
        // Going through each character in the file and assigning it to the corresponding spot in the network
        for (int i = 0; i < line.length(); i++)
        {
            if (isdigit(line[i]) || line[i] == '-' || line[i] == '.' || line[i] == 'e') { number_holder += line[i]; }

            // making sure the previous char was not a space so this isn't done twice
            // and making sure the number_holder isn't empty
            else if (!isspace(line[i - 1]) && number_holder != "")
            {
                temp_d[node_on] = (stod(number_holder));

                node_on++;
                number_holder = "";
            }
        }
        Output_Testing_Data.push_back(temp_d);

        node_on = 0;
        number_holder = "";
    }
    Correct_Output.close();

    Testing_Data_Size = Input_Testing_Data.size();
}

//Fuction to print all training data, both inputs and outputs
void Data::PRINT_Training_Data()
{
    cout << "Training Data (" << Training_Data_Size << ")" << endl;

    for (int i = 0; i < Training_Data_Size; i++)
    {
        cout << i << "   Input: ";
        for (int x = 0; x < Input_Training_Data[i].size(); x++)
        {
            cout << Input_Training_Data[i][x] << " ";
        }
        cout << "       Output: ";
        for (int x = 0; x < Output_Training_Data[i].size(); x++)
        {
            cout << Output_Training_Data[i][x] << " ";
        }
        cout << endl;
    }
}

//Fuction to print all testing data, both inputs and outputs
void Data::PRINT_Testing_Data()
{
    cout << "Testing Data (" << Testing_Data_Size << ")" << endl;
    for (int i = 0; i < Testing_Data_Size; i++)
    {
        cout << i << "   Input: ";
        for (int x = 0; x < Input_Testing_Data[i].size(); x++)
        {
            cout << Input_Testing_Data[i][x] << " ";
        }
        cout << "       Output: ";
        for (int x = 0; x < Output_Testing_Data[i].size(); x++)
        {
            cout << Output_Testing_Data[i][x] << " ";
        }

        cout << endl;
    }
}

//This function randomly picks two spots in a vector and swaps them, it does this Shuffle_Number many times
void Data::RANDOMIZE_Epoch(int Shuffle_Number)
{
    //Holders of which positions will be swapped
    int position_1, position_2;

    //two holders for the information in the Input_Testing that is being swapped
    vector<long double> holder_1;
    vector<double> holder_2;

    //Running though shuffle Shuffle_Number of times
    for (int i = 0; i < Shuffle_Number; i++)
    {
        //Getting two random positions in the deck, the size of both vectors is the same and the same two spots will be swapped with both vetors
        position_1 = rand() % Input_Training_Data.size();
        position_2 = rand() % Input_Training_Data.size();

        //Swapping Input_Training_Data
        holder_1 = Input_Training_Data[position_1];
        Input_Training_Data[position_1] = Input_Training_Data[position_2];
        Input_Training_Data[position_2] = holder_1;

        //Swapping Output_Training_Data
        holder_2 = Output_Training_Data[position_1];
        Output_Training_Data[position_1] = Output_Training_Data[position_2];
        Output_Training_Data[position_2] = holder_2;
    }
}

//Used to generate instructions on how to shuffle epoch
void Data::SETUP_RANDOMIZE_Shuffle(int Shuffle_Number)
{
    if (Shuffle_Instructions.size() != 0)
    {
        cout << "Shuffle_Instructions already initialized" << endl;
        return;
    }

    //Holds shuffle data to be pushed back to Shuffle_Instructions
    Shuffle_Data temp_shuffle_data;

    for (int i = 0; i < Shuffle_Number; i++)
    {
        //Generating random to and from shuffle data depending on size of training data
        temp_shuffle_data.to = rand() % Input_Training_Data.size();
        temp_shuffle_data.from = rand() % Input_Training_Data.size();

        //Saving shuffle data to instruction vector
        Shuffle_Instructions.push_back(temp_shuffle_data);
    }

    //Setting Shuffle_Instructions_size
    Shuffle_Instructions_Size = Shuffle_Number;
}

//Used to shuffle epoch the exact same way each time
void Data::Standard_RANDOMIZE_Epoch()
{
    if (Shuffle_Instructions_Size == 0)
    {
        cout << "No Data to shuffle" << endl;
        return;
    }

    //two holders for the information in the Input_Testing that is being swapped
    vector<long double> holder_1;
    vector<double> holder_2;

    for (int i = 0; i < Shuffle_Instructions_Size; i++)
    {
        //Swapping Input_Training_Data
        holder_1 = Input_Training_Data[Shuffle_Instructions[i].to];
        Input_Training_Data[Shuffle_Instructions[i].to] = Input_Training_Data[Shuffle_Instructions[i].from];
        Input_Training_Data[Shuffle_Instructions[i].from] = holder_1;

        //Swapping Output_Training_Data
        holder_2 = Output_Training_Data[Shuffle_Instructions[i].to];
        Output_Training_Data[Shuffle_Instructions[i].to] = Output_Training_Data[Shuffle_Instructions[i].from];
        Output_Training_Data[Shuffle_Instructions[i].from] = holder_2;
    }
}