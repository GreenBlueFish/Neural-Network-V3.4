#ifndef NEWNET_H
#define NEWNET_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>

using namespace std;

class Newnet
{
private:
	struct extra_connection;

	struct Node {
		int Act_func = 0;
		double value_act;
		double value_un_act;

		double bias;

		vector<extra_connection> found_extra;
		vector<extra_connection> backward_extra;

		double back_prop_data;

	};
	struct extra_connection {
		Node* node_connection;
		double weight;
	};
	struct layer {
		vector<Node*> layer_nodes;
		vector<vector<double>> weights;
	};

	//For vector of activation function
	typedef double func(vector<double>);
	typedef func* ptr_func;
	typedef vector<ptr_func> ActFuncVect;
	ActFuncVect Activation_Function;        //Holds all pointers to activation function functions
	ActFuncVect D_Activation_Function;      //Holds all pointers to derived activation fuinction functions

public:
	vector<layer> Network;


};

#endif