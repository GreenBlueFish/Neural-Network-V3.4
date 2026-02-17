#ifndef DISCRETEVALUES_H
#define DISCRETEVALUES_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <cstring>
#include <sstream>

using namespace std;

class Discrete
{
private:

public:
	vector<double> Values;

	//Creates all discrete values for the network weights and biases
	void Create_Values(double start_point, int number_of_values, double spacing);

	//Convert calculated value to it's closest discrete value using boolean search algorithm
	double Get_Closest_Value_Linear(double input_value);

	void Divide_All_Values(double denominator_value);

	//Printing all values
	void print_values();
};

#endif