from setuptools import find_packages, setup


TESTS_REQUIRE = [
    "pytest",
]


with open("README.md", "r") as fh:
    long_description = fh.read()

setup(
     name='drlhp',
     version='0.1',
     scripts=[],
     author="Matthew Rahtz, Updated by Cody Wild",
     author_email="codywild@berkeley.edu",
     description="More general implementation of Deep RL from Human Preferences",
     install_requires=[
         "scipy",
         "matplotlib",
         "gymnasium[atari]",
         "tensorflow",
         "tf-keras>=2.15,<3",  # Required for tf.compat.v1.layers compatibility
         "opencv-python",
         "pyglet",
     ],
     extras_require={
        "dev": TESTS_REQUIRE,
     },
     tests_require=TESTS_REQUIRE,
     dependency_links=['http://github.com/mrahtz/gym-moving-dot/tarball/master#egg=gym-moving-dot'],
     long_description=long_description,
     packages=find_packages(exclude=["tests"]),
     classifiers=[
         "Programming Language :: Python :: 3",
         "License :: OSI Approved :: MIT License",
         "Operating System :: OS Independent",
     ],
 )
