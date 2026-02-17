#ifndef MAP_H
#define MAP_H

#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <cstring>
#include <sstream>

using namespace std;

class MAP
{
private:
	vector<vector<bool>> map;

public:
	void create_map(int height, int width, bool initial_values);

	void change_value(int height_pos, int width_pos, bool value);

	void insert_map(vector<vector<bool>> New_Map);

	bool look_up_val(int height_pos, int width_pos);

	void print_map();

};


#endif
