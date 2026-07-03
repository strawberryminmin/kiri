from setuptools import setup, find_packages
with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name= "MedAI",
    packages= find_packages(),
    install_requires=requirements, 
)