import os
import sys
import time 


T = time.time


class TimeChecker:
    def __init__(self, print_on=True):
        self.current_start = 0
        self.start_times = []
        self.start_names = []
        self.spaces = ' '*150
        self.print_on = print_on
    
    def get_space(self):
        return self.spaces[:self.current_start*4]
    
    def get_time_name(self):
        return self.start_times.pop(), self.start_names.pop()

    def start(self, name):
        if self.print_on:
            print(self.get_space()+name+' START')
        self.start_names.append(name)
        self.current_start += 1
        self.start_times.append(T())

    def end(self):
        t = T()
        self.current_start -= 1
        s, name = self.get_time_name() 
        if self.print_on:
            print(self.get_space()+name+' END', t-s)
