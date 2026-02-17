#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <sstream>

#include "DiscreteValues.h"

using namespace std;

//Creates all discrete values for the network weights and biases
void Discrete::Create_Values(double start_point, int number_of_values, double spacing)
{
	double value = start_point;

	for (int i = 0; i < number_of_values; i++)
	{
		Values.push_back(value);
		value += spacing;
	}
}

//Convert calculated value to it's closest discrete value using boolean search algorithm
double Discrete::Get_Closest_Value_Linear(double input_value)
{
	//Checking if the input_value is less than the lowest discrete value
	if (input_value <= Values[0]) return Values[0];

	//Checking if the input_value is greater than the highest discrete value
	if (input_value >= Values[Values.size() - 1]) return Values[Values.size() - 1];

	double low_difference, high_difference;
	
	//Going through all other combinations
	for (int i = 1; i < Values.size(); i++)
	{
		//cout << "Values[i-1]: " << Values[i - 1] << "    Input_Value: " << input_value << "    Values[i]: " << Values[i] << endl;
		if ((Values[i - 1] < input_value) && (input_value < Values[i]))
		{
			low_difference = input_value - Values[i - 1];
			high_difference = Values[i] - input_value;

			if (low_difference < high_difference) return Values[i - 1];
			else return Values[i];
		}
		else if (Values[i] == input_value) return Values[i];
	}
	return 0;
}

void Discrete::Divide_All_Values(double denominator_value)
{
	for (int i = 0; i < Values.size(); i++) Values[i] = (Values[i] / denominator_value);
}

//Printing all values
void Discrete::print_values()
{
	for (int i = 0; i < Values.size(); i++)
	{
		cout << Values[i] << "  ";

		if ((i % 10) == 0) cout << endl;
	}
}