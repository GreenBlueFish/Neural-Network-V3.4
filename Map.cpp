#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <sstream>
#include "Map.h"

using namespace std;

void MAP::create_map(int height, int width, bool initial_values)
{
	//Deleting Map
	map.clear();

	//Creating map height layer
	vector<bool> temp_map_height(height, initial_values);

	//Creating map width layer
	for (int i = 0; i < width; i++) map.push_back(temp_map_height);

	temp_map_height.clear();
}

void MAP::change_value(int height_pos, int width_pos, bool value)
{
	//Making sure coords are not outside of the map's coords
	if (width_pos >= map.size())
	{
		cout << "width value is outsize of the map" << endl;
		return;
	}
	if (map.size() > 0 && height_pos >= map[0].size())
	{
		cout << "height value is outsize of the map" << endl;
		return;
	}

	//Changing value of position
	map[height_pos][width_pos] = value;
}

void MAP::insert_map(vector<vector<bool>> New_Map)
{
	map.clear();
}

bool MAP::look_up_val(int height_pos, int width_pos)
{
	//Making sure coords are not outside of the map's coords
	if (width_pos >= map.size())
	{
		cout << "width value is outsize of the map" << endl;
		return 0;
	}
	if (map.size() > 0 && height_pos >= map[0].size())
	{
		cout << "height value is outsize of the map" << endl;
		return 0;
	}

	return map[height_pos][width_pos];
}

void MAP::print_map()
{
	for (int y = 0; y < map.size(); y++)
	{
		for (int x = 0; x < map[0].size(); x++)
		{
			cout << map[y][x] << " ";
		}
		cout << endl;
	}
}