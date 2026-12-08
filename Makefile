# optional shortcuts:  make run   (runs the 4 notebooks in order, needs jupyter)
run:
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 00_RouteSure_From_Business_To_Features.ipynb
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_FEFE_Train_Only.ipynb
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 02_Train_Validate_Models.ipynb
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 03_Untouched_Test_Scoring.ipynb
