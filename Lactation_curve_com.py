#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  5 08:39:49 2021

@author: yifansong
"""
import pandas as pd
import numpy as np
from scipy.optimize import least_squares

class Lactation_curve:
    
    '''
    Lactation_curve is a class to calculate the lactation curve 
    using iterative Wood model with changeable threshold

    '''
    
    def __init__(self,data,name):
        '''
        clarify variables
        
        '''

        self.name = name    # name the calculated column ('tmy','mylf','mylr','myrf','myrr')
        self.data = data[(data['dim']>0)&(data['dim']<305)] # using previous 305 days to estimate the lactation curve
        self.initialvalue = data[self.name].mean() # initial value for first parameter of Wood model
        self.theta = np.array([self.initialvalue,0.25,0.003]) #parameter of Wood model, initial value is (mean(data), 0.25,0.003)
        self.ulf = None #results of least square estimation
        self.threshold = [] # document the change of threshold for each iteration
        self.RMSE = [] #document the rmse for each iteration
        self.lowerbound = pd.DataFrame()
        self.a =1.6 #threshold to exclude data
        self.num_p=[] #document the changes of ratio between positive and negative residuals
        self.p=0 # ratio between average of positive and negative residuals
        self.postive_res=[]  #document the changes average of positive residuals for each iteration
        self.neg_res = [] #document the changes average of negative residuals for each iteration
        self.THETA = []
        
        
        
    def wood(self,theta: float) -> float:
        '''
        Parameters
        ----------
        theta : float
            parameter for wood cure, initial value assigned by self.theta.

        Returns
        -------
        float
             wood curve
        '''
        return theta[0]*np.power(self.data['dim'],theta[1])*np.exp(-theta[2]*self.data['dim'])

    def error(self, theta):
        '''
        Parameters
        ----------
        theta : float
            parameter for wood cure, initial value assigned by self.theta.

        Returns
        -------
        float
            series of difference between wood curve and data
        '''
        return self.wood(theta)-self.data[self.name]
    
    def reg(self):
        
        '''
        Returns
        -------
        least square estimation of wood curve, residuals series, ratio between average of positive and negative residuals
        '''
        
        self.ulf = least_squares(self.error, self.theta,bounds=([0,0,0],[60,0.6,0.006]),loss='linear')
        self.theta = self.ulf['x']
        self.predict = self.wood(self.theta)
        self.cancha = self.data[self.name] - self.predict
        b = self.cancha[self.cancha>0].mean()
        h = self.cancha[self.cancha<0].mean()
        self.p = abs(b/h)
        return self.ulf, self.cancha,self.p
    
    

    def select(self):
        '''
        determine the excluded boundary lowerbound
        '''
        if self.p >= 1:
            self.a = 0.8
        elif (self.p < 1) & (self.p >=0.8):
            self.a = 1
        else:
            self.a = 1.6
        self.lowerbound = self.predict - self.a*np.std(self.cancha)
        self.lowerbound = self.lowerbound.map(lambda x : 0 if x<0 else x)

    
    def outlier(self):
        '''
        return the selected data for next iteration
        
        '''
        self.select()
        data_new=self.data[(self.data['dim']<30) |(self.data[self.name]>self.lowerbound)]
        self.data = data_new

    
    def test(self):
        '''
        Returns
        -------
        Iterative wood model result

        '''
        self.process  = [] #document the change of data
        self.reg() # first iteration with initial value of theta
        self.outlier() # excluded data
        self.process.append(self.data[self.name])  #document data for second iteration 
        self.THETA.append(self.theta) #document first estimated parameter
        rmse = pow(2*self.ulf['cost']/len(self.ulf['fun']),1/2) #calculate rmse
        self.RMSE.append(rmse)  #document first estimated parameter
        self.threshold.append(self.a)
        self.num_p.append(self.p)
        b = self.cancha[self.cancha>0].mean()
        h = self.cancha[self.cancha<0].mean()
        self.postive_res = [b]
        self.neg_res = [h]
        while len(self.RMSE)<20:
            self.reg()    
            self.outlier()
            self.process.append(self.data[self.name])
            self.THETA.append(self.theta)
            rmse = pow(self.ulf['cost']/len(self.ulf['fun']),1/2)
            b = self.cancha[self.cancha>0].mean()
            h =self.cancha[self.cancha<0].mean()
            self.num_p.append(self.p)
            self.postive_res.append(b)
            self.neg_res.append(h)
            self.RMSE.append(rmse)
            self.threshold.append(self.a)
            if abs(self.RMSE[-1] - self.RMSE[-2])<0.1:
                break


















