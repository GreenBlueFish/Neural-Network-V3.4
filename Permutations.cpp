#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>

#include "Permutations.h"

using namespace std;


//Finds next row that is needed to be updated
int Permutations::row_finder(int row_number)
{
    //Exit case, no row can be updated
    if (row_number == -1) { return -1; }

    //seeing if row "row_number" can be updated, if so return that row number
    if (P_on[row_number] < permutations[row_number].size() - 1) { return row_number; }

    //If row "row_number" can't be updated then check next row to the left
    else { final_row_value = row_finder(row_number - 1); }

    //Returning final value once/if row is found
    return final_row_value;
}

//Generates all possible permutations of the 2D vector "Permutations"
void Permutations::Permutation_Generator(vector<vector<int>> permutation_layout, bool reset_data)
{

    if (reset_data)
    {
        //Resetting all data for future use
        permutations.clear();
        P_on.clear();
        final_row_value = 0;
        Total_Permutations.clear();
    }

    //Initializing Data
    //Copying vector permutation_layout to usable class vector Permutations
    permutations = permutation_layout;

    //Initializing P_on
    for (int i = 0; i < permutation_layout.size(); i++)
    {
        P_on.push_back(0);
    }

    //Running Permutation Generator Algorithm
    //Holds row of what P_on must be updated
    int escape_value = row_finder(permutations.size() - 1);

    while (escape_value != -1)
    {
        //Clearing Temp_vect so new permutation can be added to it
        Temp_Vect.clear();

        //Creating new permutation
        for (int i = 0; i < P_on.size(); i++) { Temp_Vect.push_back(permutations[i][P_on[i]]); }

        //Adding New Permutation to Total_Permutations
        Total_Permutations.push_back(Temp_Vect);


        P_on[escape_value]++;

        //Resetting all values in P_on up until row "escape_value"
        for (int i = permutations.size() - 1; i > escape_value; i--) { P_on[i] = 0; }

        escape_value = row_finder(permutations.size() - 1);

    }

    //Clearing Temp_vect so new permutation can be added to it
    Temp_Vect.clear();

    //Creating last permutation value
    for (int i = 0; i < P_on.size(); i++) { Temp_Vect.push_back(permutations[i][permutations[i].size() - 1]); }

    //Adding New Permutation to Total_Permutations
    Total_Permutations.push_back(Temp_Vect);

}