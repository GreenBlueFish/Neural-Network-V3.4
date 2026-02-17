#ifndef PERMUTATIONS_H
#define PERMUTATIONS_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>

using namespace std;

class Permutations
{
private:
	//Holds and builds each new permutation until it is stored into Tota_Permutations
	vector<int> Temp_Vect;

	//Holds all desired Permutations
	vector<vector<int>> permutations;

	//Holds row Position of Permutation on
	vector<int> P_on;

	//Holds the value of what row must be changed
	int final_row_value = 0;

	//Finds next row that is needed to be updated
	int row_finder(int row_number);

public:
	//Holds all permutations that will be fed to network
	vector<vector<int>> Total_Permutations;

	//Generates all possible permutations of the 2D vector "permutations"
	void Permutation_Generator(vector<vector<int>> permutation_layout, bool reset_data);
};

#endif 