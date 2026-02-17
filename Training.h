#ifndef TRAINING_H
#define TRAINING_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>

using namespace std;

//Function for used for creating data
double Function(double input);

//Used to store data on how to shuffle epoch
struct Shuffle_Data
{
	int to, from;
};

class Data
{
private:
	vector<Shuffle_Data> Shuffle_Instructions;
	int Shuffle_Instructions_Size = 0;

public:
	//These two vectors hold all of the input and output training data
	vector<vector<long double>> Input_Training_Data;
	vector<vector<double>> Output_Training_Data;

	//These two vectors hold all of the input and output testing data
	vector<vector<long double>> Input_Testing_Data;
	vector<vector<double>> Output_Testing_Data;

	//This is here because it's convenient to not have to continually find the size of the vectors above
	int Training_Data_Size = 0;

	//This is here because it's convenient to not have to continually find the size of the vectors above
	int Testing_Data_Size = 0;

	//Holds all Layer Size information so it doesn't need to be inputted into a function mutiliple times 
	int First_Layer_Size = 0, Last_Layer_Size = 0;

	double low_range = -1, high_range = 1, decimal_numbers = 100;

	//For generating random numbers
	double random_generator();

	//This Function Creates Training Data
	void CREATE_Training_Data(bool Add_on_data, int Amount_Training_Data);

	//This Function Creates Testing Data
	void CREATE_Testing_Data(bool Add_on_data, int Amount_Testing_Data);

	//Extracts and stores the data used for training and saves it to Input_Data, and Output_Data
	void GRAB_Training_Data(string Input_File, string Output_File);

	//Extracts and stores testing data, this could be used above but if only testing is wanted then this doesn't need to be done
	void GRAB_Testing_Data(string Input_File, string Output_File);

	//Fuction to print all training data, both inputs and outputs
	void PRINT_Training_Data();

	//Fuction to print all testing data, both inputs and outputs
	void PRINT_Testing_Data();

	//This shuffles the Input_Training_Data alongside the Output_Training_Data
	void RANDOMIZE_Epoch(int Shuffle_Number);

	//Used to generate instructions on how to shuffle epoch
	void SETUP_RANDOMIZE_Shuffle(int Shuffle_Number);

	//Used to shuffle epoch the exact same way each time
	void Standard_RANDOMIZE_Epoch();
};

#endif 